// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

// Section "kernel_wrappers": every batched-kernel wrapper with an empty batch,
// including the odd-crop ones used only without hardware ROI decode.
#include "coverage_extended.h"
#include "internals.h"

void Section_kernel_wrappers() {
  hipStream_t st = nullptr;
  CHECK(hipStreamCreate(&st) == hipSuccess);
  ColorConvertRGBAToRGBBatched(st, 1, 1, nullptr, 0);
  ConvertInterleavedUVToPlanarUVBatched(st, 1, 1, nullptr, 0);
  ExtractYFromPackedYUYVBatched(st, 1, 1, nullptr, 0);
  ConvertPackedYUYVToPlanarYUVBatched(st, 1, 1, nullptr, 0);
  ConvertPackedYUYVToPlanarYUVOddLeftBatched(st, 1, 1, nullptr, 0);
  CopyYUYVOddLeftBatched(st, 1, 1, nullptr, 0);
  ColorConvertYUVToRGBBatched(st, 1, 1, nullptr, 0);
  ColorConvertYUVToRGBOddCropBatched(st, 1, 1, nullptr, 0);
  ColorConvertYUVToRGBPlanarBatched(st, 1, 1, nullptr, 0);
  ColorConvertYUVToRGBPlanarOddCropBatched(st, 1, 1, nullptr, 0);
  (void)hipGetLastError();
  (void)hipStreamSynchronize(st);
  (void)hipStreamDestroy(st);
}
