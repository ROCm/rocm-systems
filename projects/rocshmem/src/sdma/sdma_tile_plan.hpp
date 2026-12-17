/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *****************************************************************************/

#ifndef LIBRARY_SRC_SDMA_SDMA_TILE_PLAN_HPP_
#define LIBRARY_SRC_SDMA_SDMA_TILE_PLAN_HPP_

#include <hip/hip_runtime.h>
#include <stdint.h>

#include "sdma_pkt_struct.h"

/*
 * Maps an N-dimensional strided tile copy onto SDMA packets.
 *
 * The innermost dimension that is unit-stride on both sides becomes the contiguous X run of a
 * linear sub-window packet. Remaining dimensions are merged where packed, then ordered by stride:
 * the smallest becomes Y (pitch), the next Z (slice pitch) and a third, if any, W, which is
 * iterated in software with one set of packets per index. Each of X, Y and Z is split at its
 * packet field limit. A fully packed tile becomes linear copy packets instead.
 *
 * Packet i of a plan is a pure function of the plan, so emission needs no per-packet state.
 */

namespace sdma_anvil {

constexpr uint64_t kSubWindowMaxX     = 1ull << SDMA_PKT_COPY_LINEAR_SUB_WINDOW::rect_xy_bits;
constexpr uint64_t kSubWindowMaxY     = 1ull << SDMA_PKT_COPY_LINEAR_SUB_WINDOW::rect_xy_bits;
constexpr uint64_t kSubWindowMaxZ     = 1ull << SDMA_PKT_COPY_LINEAR_SUB_WINDOW::rect_z_bits;
constexpr uint64_t kSubWindowMaxPitch = 1ull << SDMA_PKT_COPY_LINEAR_SUB_WINDOW::pitch_bits;
constexpr uint64_t kSubWindowMaxSlice = 1ull << SDMA_PKT_COPY_LINEAR_SUB_WINDOW::slice_bits;
// Largest gfx9 linear copy that keeps 32-byte alignment between chunks (matches ROCr).
constexpr uint64_t kLinearCopyMaxBytes = 0x3fffe0;
// Bounds the ring space one tile reserves; larger plans take the CU copy path.
constexpr uint32_t kTileMaxPackets = 128;
constexpr int kTileMaxDims         = 4;

struct TileDim {
  uint64_t ext;
  uint64_t src_stride;  // bytes
  uint64_t dst_stride;  // bytes
};

struct TilePlan {
  uint64_t src;
  uint64_t dst;
  uint64_t x_elems;  // contiguous run, in 2^element-byte elements
  TileDim y;         // ext == 1 when unused
  TileDim z;
  TileDim w;
  uint32_t element;     // log2 of the element size in bytes (0..4)
  uint32_t nx, ny, nz;  // packets per dimension (sub-window); nx counts linear chunks
  uint32_t num_packets;
  bool linear;
};

__host__ __device__ inline uint32_t tileCtz16(uint64_t v) {
  return static_cast<uint32_t>(__builtin_ctzll(v | 16));
}

__host__ __device__ inline uint64_t tileCeilDiv(uint64_t a, uint64_t b) {
  return (a + b - 1) / b;
}

__host__ __device__ inline void tileRemoveDim(TileDim* d, int* n, int i) {
  for (int k = i; k + 1 < *n; k++)
    d[k] = d[k + 1];
  (*n)--;
}

/*
 * Plans a copy of a tile with ndim dimensions of extent ext[] and element strides src_s[]/dst_s[]
 * from src to dst. Returns false when the tile has no dimension that is unit-stride on both sides,
 * a pitch does not fit its packet field, or the plan needs more than kTileMaxPackets packets.
 * An empty tile yields a plan with no packets.
 */
__host__ __device__ inline bool planTile(uint64_t dst, uint64_t src, const uint64_t* ext,
                                         const uint64_t* src_s, const uint64_t* dst_s, int ndim,
                                         uint64_t elem_bytes, TilePlan* plan) {
  *plan     = {};
  plan->src = src;
  plan->dst = dst;
  plan->y = plan->z = plan->w = TileDim{1, 0, 0};
  if (ndim < 1 || ndim > kTileMaxDims || elem_bytes == 0)
    return false;

  TileDim d[kTileMaxDims];
  int n = 0;
  for (int i = 0; i < ndim; i++) {
    if (ext[i] == 0)
      return true;
    if (ext[i] > 1)
      d[n++] = TileDim{ext[i], src_s[i] * elem_bytes, dst_s[i] * elem_bytes};
  }

  uint64_t x_bytes = elem_bytes;
  int xi           = -1;
  for (int i = n - 1; i >= 0 && xi < 0; i--) {
    if (d[i].src_stride == elem_bytes && d[i].dst_stride == elem_bytes)
      xi = i;
  }
  if (n > 0 && xi < 0)
    return false;
  if (xi >= 0) {
    x_bytes = d[xi].ext * elem_bytes;
    tileRemoveDim(d, &n, xi);
  }

  // Fold dimensions packed against the run into it, then packed outer pairs into each other.
  for (bool merged = true; merged;) {
    merged = false;
    for (int i = 0; i < n && !merged; i++) {
      if (d[i].src_stride == x_bytes && d[i].dst_stride == x_bytes) {
        x_bytes *= d[i].ext;
        tileRemoveDim(d, &n, i);
        merged = true;
      }
    }
  }
  for (bool merged = true; merged;) {
    merged = false;
    for (int i = 0; i < n && !merged; i++) {
      for (int j = 0; j < n && !merged; j++) {
        if (i != j && d[i].src_stride == d[j].ext * d[j].src_stride &&
            d[i].dst_stride == d[j].ext * d[j].dst_stride) {
          d[j].ext *= d[i].ext;
          tileRemoveDim(d, &n, i);
          merged = true;
        }
      }
    }
  }

  if (n == 0) {
    plan->linear          = true;
    plan->x_elems         = x_bytes;
    const uint64_t chunks = tileCeilDiv(x_bytes, kLinearCopyMaxBytes);
    if (chunks > kTileMaxPackets)
      return false;
    plan->nx = static_cast<uint32_t>(chunks);
    plan->ny = plan->nz = 1;
    plan->num_packets   = plan->nx;
    return true;
  }

  // Smallest stride first so it gets the narrow pitch field.
  for (int i = 1; i < n; i++) {
    for (int j = i; j > 0; j--) {
      const uint64_t a =
          d[j - 1].src_stride > d[j - 1].dst_stride ? d[j - 1].src_stride : d[j - 1].dst_stride;
      const uint64_t b = d[j].src_stride > d[j].dst_stride ? d[j].src_stride : d[j].dst_stride;
      if (b >= a)
        break;
      const TileDim t = d[j];
      d[j]            = d[j - 1];
      d[j - 1]        = t;
    }
  }

  TileDim y       = d[0];
  TileDim z       = n > 1 ? d[1] : TileDim{1, 0, 0};
  const TileDim w = n > 2 ? d[2] : TileDim{1, 0, 0};

  // Rows and slices must not overlap the run they step over.
  if (y.src_stride < x_bytes || y.dst_stride < x_bytes)
    return false;
  if (z.ext > 1 && (z.src_stride < x_bytes || z.dst_stride < x_bytes))
    return false;

  uint32_t e  = tileCtz16(x_bytes);
  auto narrow = [&e](uint64_t v) {
    const uint32_t c = tileCtz16(v);
    if (c < e)
      e = c;
  };
  narrow(src & 3);
  narrow(dst & 3);
  narrow(y.src_stride);
  narrow(y.dst_stride);
  if (z.ext > 1) {
    narrow(z.src_stride);
    narrow(z.dst_stride);
  }
  if (w.ext > 1) {
    narrow(w.src_stride);
    narrow(w.dst_stride);
  }

  // A single outer dimension too wide for the pitch can step as Z instead.
  if ((y.src_stride >> e) > kSubWindowMaxPitch || (y.dst_stride >> e) > kSubWindowMaxPitch) {
    if (z.ext > 1)
      return false;
    z = y;
    y = TileDim{1, 0, 0};
  }
  if (z.ext > 1 &&
      ((z.src_stride >> e) > kSubWindowMaxSlice || (z.dst_stride >> e) > kSubWindowMaxSlice)) {
    return false;
  }

  const uint64_t x_elems = x_bytes >> e;
  const uint64_t nx      = tileCeilDiv(x_elems, kSubWindowMaxX);
  const uint64_t ny      = tileCeilDiv(y.ext, kSubWindowMaxY);
  const uint64_t nz      = tileCeilDiv(z.ext, kSubWindowMaxZ);
  if (nx > kTileMaxPackets || ny > kTileMaxPackets || nz > kTileMaxPackets ||
      w.ext > kTileMaxPackets) {
    return false;
  }
  const uint64_t total = nx * ny * nz * w.ext;
  if (total > kTileMaxPackets)
    return false;

  plan->x_elems     = x_elems;
  plan->y           = y;
  plan->z           = z;
  plan->w           = w;
  plan->element     = e;
  plan->nx          = static_cast<uint32_t>(nx);
  plan->ny          = static_cast<uint32_t>(ny);
  plan->nz          = static_cast<uint32_t>(nz);
  plan->num_packets = static_cast<uint32_t>(total);
  return true;
}

__host__ __device__ inline SDMA_PKT_COPY_LINEAR makeTileLinearPacket(const TilePlan& plan,
                                                                     uint32_t i) {
  const uint64_t off   = static_cast<uint64_t>(i) * kLinearCopyMaxBytes;
  const uint64_t left  = plan.x_elems - off;
  const uint64_t bytes = left < kLinearCopyMaxBytes ? left : kLinearCopyMaxBytes;
  const uint64_t src   = plan.src + off;
  const uint64_t dst   = plan.dst + off;

  SDMA_PKT_COPY_LINEAR pkt             = {};
  pkt.HEADER_UNION.op                  = SDMA_OP_COPY;
  pkt.HEADER_UNION.sub_op              = SDMA_SUBOP_COPY_LINEAR;
  pkt.COUNT_UNION.count                = static_cast<uint32_t>(bytes - 1);
  pkt.SRC_ADDR_LO_UNION.src_addr_31_0  = static_cast<uint32_t>(src);
  pkt.SRC_ADDR_HI_UNION.src_addr_63_32 = static_cast<uint32_t>(src >> 32);
  pkt.DST_ADDR_LO_UNION.dst_addr_31_0  = static_cast<uint32_t>(dst);
  pkt.DST_ADDR_HI_UNION.dst_addr_63_32 = static_cast<uint32_t>(dst >> 32);
  return pkt;
}

__host__ __device__ inline SDMA_PKT_COPY_LINEAR_SUB_WINDOW makeTileSubWindowPacket(
    const TilePlan& plan, uint32_t i) {
  const uint32_t ix = i % plan.nx;
  i /= plan.nx;
  const uint32_t iy = i % plan.ny;
  i /= plan.ny;
  const uint32_t iz = i % plan.nz;
  const uint32_t iw = i / plan.nz;

  const uint32_t e      = plan.element;
  const uint64_t x0     = static_cast<uint64_t>(ix) * kSubWindowMaxX;
  const uint64_t y0     = static_cast<uint64_t>(iy) * kSubWindowMaxY;
  const uint64_t z0     = static_cast<uint64_t>(iz) * kSubWindowMaxZ;
  const uint64_t xcount = plan.x_elems - x0 < kSubWindowMaxX ? plan.x_elems - x0 : kSubWindowMaxX;
  const uint64_t ycount = plan.y.ext - y0 < kSubWindowMaxY ? plan.y.ext - y0 : kSubWindowMaxY;
  const uint64_t zcount = plan.z.ext - z0 < kSubWindowMaxZ ? plan.z.ext - z0 : kSubWindowMaxZ;

  const uint64_t src = plan.src + (x0 << e) + y0 * plan.y.src_stride + z0 * plan.z.src_stride +
                       iw * plan.w.src_stride;
  const uint64_t dst = plan.dst + (x0 << e) + y0 * plan.y.dst_stride + z0 * plan.z.dst_stride +
                       iw * plan.w.dst_stride;
  const uint64_t src_pitch = plan.y.ext > 1 ? plan.y.src_stride >> e : xcount;
  const uint64_t dst_pitch = plan.y.ext > 1 ? plan.y.dst_stride >> e : xcount;

  SDMA_PKT_COPY_LINEAR_SUB_WINDOW pkt    = {};
  pkt.HEADER_UNION.op                    = SDMA_OP_COPY;
  pkt.HEADER_UNION.sub_op                = SDMA_SUBOP_COPY_LINEAR_SUB_WINDOW;
  pkt.HEADER_UNION.element               = e;
  pkt.SRC_ADDR_LO_UNION.src_addr_31_0    = static_cast<uint32_t>(src & ~3ull);
  pkt.SRC_ADDR_HI_UNION.src_addr_63_32   = static_cast<uint32_t>(src >> 32);
  pkt.SRC_PARAMETER_1_UNION.src_offset_x = static_cast<uint32_t>((src & 3) >> e);
  pkt.SRC_PARAMETER_2_UNION.src_pitch    = static_cast<uint32_t>(src_pitch - 1);
  pkt.SRC_PARAMETER_3_UNION.src_slice_pitch =
      plan.z.ext > 1 ? static_cast<uint32_t>((plan.z.src_stride >> e) - 1) : 0;
  pkt.DST_ADDR_LO_UNION.dst_addr_31_0    = static_cast<uint32_t>(dst & ~3ull);
  pkt.DST_ADDR_HI_UNION.dst_addr_63_32   = static_cast<uint32_t>(dst >> 32);
  pkt.DST_PARAMETER_1_UNION.dst_offset_x = static_cast<uint32_t>((dst & 3) >> e);
  pkt.DST_PARAMETER_2_UNION.dst_pitch    = static_cast<uint32_t>(dst_pitch - 1);
  pkt.DST_PARAMETER_3_UNION.dst_slice_pitch =
      plan.z.ext > 1 ? static_cast<uint32_t>((plan.z.dst_stride >> e) - 1) : 0;
  pkt.RECT_PARAMETER_1_UNION.rect_x = static_cast<uint32_t>(xcount - 1);
  pkt.RECT_PARAMETER_1_UNION.rect_y = static_cast<uint32_t>(ycount - 1);
  pkt.RECT_PARAMETER_2_UNION.rect_z = static_cast<uint32_t>(zcount - 1);
  return pkt;
}

}  // namespace sdma_anvil

#endif  // LIBRARY_SRC_SDMA_SDMA_TILE_PLAN_HPP_
