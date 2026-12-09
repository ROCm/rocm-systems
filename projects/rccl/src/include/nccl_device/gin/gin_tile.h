/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Backend-agnostic geometry for GIN tile transfers (ncclGin::putTile/getTile).
//
// A user tile is up to 4 dimensions with per-side element strides. It is
// normalized into a canonical form:
//
//   * "unit": the largest block of contiguous bytes that is contiguous on BOTH
//     sides (unitBytes). Packed inner dimensions are folded into it.
//   * ndim (0..4) remaining dimensions, outermost first, with extents and
//     per-side byte strides. Extent-1 dimensions are dropped and adjacent
//     dimensions that are mutually packed on both sides are merged.
//
// The tile is then a set of numRuns() contiguous runs of unitBytes each.
// ndim == 0 means the whole tile is one contiguous run.
//
// Everything here is plain arithmetic usable from host and device so the
// geometry can be unit-tested on the host.

#ifndef _NCCL_DEVICE_GIN_TILE_H_
#define _NCCL_DEVICE_GIN_TILE_H_

#include <stddef.h>
#include <stdint.h>

#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(GIN_TILE_HOST_ONLY)
#define NCCL_GIN_TILE_HD __host__ __device__ __forceinline__
#else
#define NCCL_GIN_TILE_HD inline
#endif

#define NCCL_GIN_TILE_MAX_NDIM 4

struct ncclGinTileDesc {
  size_t unitBytes;                        // bytes per contiguous run (0 => empty tile)
  int ndim;                                // remaining dims, 0..NCCL_GIN_TILE_MAX_NDIM, outermost first
  size_t ext[NCCL_GIN_TILE_MAX_NDIM];      // extents of the remaining dims
  size_t dstStride[NCCL_GIN_TILE_MAX_NDIM]; // byte strides on the destination side
  size_t srcStride[NCCL_GIN_TILE_MAX_NDIM]; // byte strides on the source side
};

// Build a normalized descriptor. Strides/extents are in elements, dimension
// ndim-1 is innermost (rocSHMEM tile ordering). Returns false on invalid input
// (ndim out of range or elemSize == 0). A tile with any zero extent yields
// unitBytes == 0 (empty).
NCCL_GIN_TILE_HD bool ncclGinTileMake(ncclGinTileDesc* d, const size_t* dstStrides, const size_t* srcStrides,
                                      const size_t* extents, int ndim, size_t elemSize) {
  d->unitBytes = 0;
  d->ndim = 0;
  if (ndim < 1 || ndim > NCCL_GIN_TILE_MAX_NDIM || elemSize == 0) return false;
  for (int i = 0; i < ndim; i++) {
    if (extents[i] == 0) return true;  // empty tile
  }

  // Gather non-trivial dims (extent > 1), converting strides to bytes.
  size_t ext[NCCL_GIN_TILE_MAX_NDIM], ds[NCCL_GIN_TILE_MAX_NDIM], ss[NCCL_GIN_TILE_MAX_NDIM];
  int n = 0;
  for (int i = 0; i < ndim; i++) {
    if (extents[i] == 1) continue;
    ext[n] = extents[i];
    ds[n] = dstStrides[i] * elemSize;
    ss[n] = srcStrides[i] * elemSize;
    n++;
  }

  // Fold packed innermost dims into the contiguous unit.
  size_t unit = elemSize;
  while (n > 0 && ds[n - 1] == unit && ss[n - 1] == unit) {
    unit *= ext[n - 1];
    n--;
  }

  // Merge adjacent dims (outer i, inner i+1) that are packed on both sides.
  int m = 0;
  for (int i = 0; i < n; i++) {
    if (m > 0 && ds[m - 1] == ds[i] * ext[i] && ss[m - 1] == ss[i] * ext[i]) {
      ext[m - 1] *= ext[i];
      ds[m - 1] = ds[i];
      ss[m - 1] = ss[i];
    } else {
      ext[m] = ext[i];
      ds[m] = ds[i];
      ss[m] = ss[i];
      m++;
    }
  }

  d->unitBytes = unit;
  d->ndim = m;
  for (int i = 0; i < m; i++) {
    d->ext[i] = ext[i];
    d->dstStride[i] = ds[i];
    d->srcStride[i] = ss[i];
  }
  return true;
}

NCCL_GIN_TILE_HD bool ncclGinTileEmpty(const ncclGinTileDesc& d) { return d.unitBytes == 0; }

NCCL_GIN_TILE_HD bool ncclGinTileIsContiguous(const ncclGinTileDesc& d) { return d.ndim == 0; }

NCCL_GIN_TILE_HD size_t ncclGinTileNumRuns(const ncclGinTileDesc& d) {
  if (d.unitBytes == 0) return 0;
  size_t r = 1;
  for (int i = 0; i < d.ndim; i++) r *= d.ext[i];
  return r;
}

NCCL_GIN_TILE_HD size_t ncclGinTileBytes(const ncclGinTileDesc& d) {
  return ncclGinTileNumRuns(d) * d.unitBytes;
}

// Byte offsets (relative to the tile origin) of run i, row-major over the
// remaining dims.
NCCL_GIN_TILE_HD void ncclGinTileRunAt(const ncclGinTileDesc& d, size_t i, size_t* dstOff, size_t* srcOff) {
  size_t dOff = 0, sOff = 0;
  for (int k = d.ndim - 1; k >= 0; k--) {
    size_t idx = i % d.ext[k];
    i /= d.ext[k];
    dOff += idx * d.dstStride[k];
    sOff += idx * d.srcStride[k];
  }
  *dstOff = dOff;
  *srcOff = sOff;
}

////////////////////////////////////////////////////////////////////////////////
// Sub-window decomposition (pitched 3-D box copies, e.g. the SDMA
// LINEAR_LARGE_SUB_WINDOW packet). The inner two remaining dims become the
// box rows (y) and slices (z); any outer dims are iterated. Boxes are banded
// so that no box exceeds maxBoxBytes.

struct ncclGinTileSubWin {
  size_t dstOff, srcOff;  // byte offset of the box origin from the tile origin
  uint32_t rectX;         // bytes per row
  uint32_t rectY;         // rows
  uint32_t rectZ;         // slices
  uint32_t dstPitch, srcPitch;           // bytes between rows
  uint64_t dstSlicePitch, srcSlicePitch; // bytes between slices
};

struct ncclGinTileSubWinPlan {
  ncclGinTileDesc d;
  int yDim, zDim;           // indices into d (or -1)
  size_t Y, Z;              // full row / slice counts
  size_t yPer, zPer;        // rows / slices per box
  size_t yBands, zBands;    // bands per outer index
  size_t nOuter;            // product of outer extents
  size_t count;             // total boxes
};

#define NCCL_GIN_TILE_MAX_PITCH ((uint64_t(1) << 32) - 1)
#define NCCL_GIN_TILE_MAX_SLICE_PITCH ((uint64_t(1) << 48) - 1)

// Returns false if the tile cannot be expressed with sub-window boxes
// (ndim == 0, a run larger than maxBoxBytes, or a pitch out of range). The
// caller should then fall back to linear copies.
NCCL_GIN_TILE_HD bool ncclGinTileSubWinPlanMake(ncclGinTileSubWinPlan* p, const ncclGinTileDesc& d,
                                                size_t maxBoxBytes) {
  p->d = d;
  p->count = 0;
  if (d.unitBytes == 0 || d.ndim == 0 || d.unitBytes > maxBoxBytes || maxBoxBytes == 0) return false;
  if (d.unitBytes > 0xFFFFFFFFull) return false;

  p->yDim = d.ndim - 1;
  p->zDim = d.ndim >= 2 ? d.ndim - 2 : -1;
  p->Y = d.ext[p->yDim];
  p->Z = p->zDim >= 0 ? d.ext[p->zDim] : 1;

  if (d.dstStride[p->yDim] > NCCL_GIN_TILE_MAX_PITCH || d.srcStride[p->yDim] > NCCL_GIN_TILE_MAX_PITCH) return false;
  if (d.dstStride[p->yDim] == 0 || d.srcStride[p->yDim] == 0) return false;
  bool zOk = p->zDim >= 0 && d.dstStride[p->zDim] <= NCCL_GIN_TILE_MAX_SLICE_PITCH &&
             d.srcStride[p->zDim] <= NCCL_GIN_TILE_MAX_SLICE_PITCH;
  if (!zOk) {
    // Treat the z dim (if any) as an outer dim instead.
    p->zDim = -1;
    p->Z = 1;
  }

  size_t rowsMax = maxBoxBytes / d.unitBytes;
  if (rowsMax > 0xFFFFFFFFull) rowsMax = 0xFFFFFFFFull;
  if (p->Y <= rowsMax) {
    p->yPer = p->Y;
    size_t slicesMax = rowsMax / p->Y;
    p->zPer = p->Z < slicesMax ? p->Z : slicesMax;
  } else {
    p->yPer = rowsMax;
    p->zPer = 1;
  }
  p->yBands = (p->Y + p->yPer - 1) / p->yPer;
  p->zBands = (p->Z + p->zPer - 1) / p->zPer;

  int innerDims = p->zDim >= 0 ? 2 : 1;
  p->nOuter = 1;
  for (int k = 0; k < d.ndim - innerDims; k++) p->nOuter *= d.ext[k];
  p->count = p->nOuter * p->zBands * p->yBands;
  return true;
}

NCCL_GIN_TILE_HD ncclGinTileSubWin ncclGinTileSubWinAt(const ncclGinTileSubWinPlan& p, size_t i) {
  const ncclGinTileDesc& d = p.d;
  ncclGinTileSubWin w;
  size_t yb = i % p.yBands;
  i /= p.yBands;
  size_t zb = i % p.zBands;
  i /= p.zBands;
  size_t outer = i;

  size_t dOff = 0, sOff = 0;
  int innerDims = p.zDim >= 0 ? 2 : 1;
  for (int k = d.ndim - innerDims - 1; k >= 0; k--) {
    size_t idx = outer % d.ext[k];
    outer /= d.ext[k];
    dOff += idx * d.dstStride[k];
    sOff += idx * d.srcStride[k];
  }
  size_t y0 = yb * p.yPer, z0 = zb * p.zPer;
  dOff += y0 * d.dstStride[p.yDim];
  sOff += y0 * d.srcStride[p.yDim];
  if (p.zDim >= 0) {
    dOff += z0 * d.dstStride[p.zDim];
    sOff += z0 * d.srcStride[p.zDim];
  }
  w.dstOff = dOff;
  w.srcOff = sOff;
  w.rectX = (uint32_t)d.unitBytes;
  w.rectY = (uint32_t)((p.Y - y0) < p.yPer ? (p.Y - y0) : p.yPer);
  w.rectZ = (uint32_t)((p.Z - z0) < p.zPer ? (p.Z - z0) : p.zPer);
  w.dstPitch = (uint32_t)d.dstStride[p.yDim];  // range-checked by ncclGinTileSubWinPlanMake
  w.srcPitch = (uint32_t)d.srcStride[p.yDim];
  w.dstSlicePitch = p.zDim >= 0 ? d.dstStride[p.zDim] : 0;
  w.srcSlicePitch = p.zDim >= 0 ? d.srcStride[p.zDim] : 0;
  return w;
}

#endif  // _NCCL_DEVICE_GIN_TILE_H_
