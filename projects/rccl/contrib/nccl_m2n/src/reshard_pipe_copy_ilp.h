/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

#ifndef NCCL_RESHARD_PIPE_COPY_ILP_H_
#define NCCL_RESHARD_PIPE_COPY_ILP_H_

/* PIPE copy sites for StagingPipeCallParams::noCopyIlpMask. */
inline constexpr int STAGING_PIPE_COPY_SITE_TRAINER_PACK = 1;
inline constexpr int STAGING_PIPE_COPY_SITE_RDMA_UNPACK = 2;
inline constexpr int STAGING_PIPE_COPY_SITE_LSA_UNPACK = 4;
inline constexpr int STAGING_PIPE_COPY_SITE_RING_FORWARD = 8;

/* Copy sites of one PIPE call that keep one load in flight per thread. configuredMask >= 0 is
 * NCCL_RESHARD_PIPE_NO_COPY_ILP and wins; -1 picks per call. On wave32 an unrolled trainer pack into
 * local-fanout leaders (also read by their LSA followers) loses bandwidth. */
inline constexpr int reshardPipeNoCopyIlpMask(int configuredMask, bool hasLocalFanout, int deviceWarpSize) {
  if (configuredMask >= 0) return configuredMask;
  return (hasLocalFanout && deviceWarpSize == 32) ? STAGING_PIPE_COPY_SITE_TRAINER_PACK : 0;
}

#endif
