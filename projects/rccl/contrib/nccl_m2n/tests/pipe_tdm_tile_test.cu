/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * pipe_tdm_tile_test.cu — staging_tdm_load_tile, the Tensor Data Mover tile
 * load the PIPE generator's LSA stage uses on gfx1250. One wave loads a tile
 * into shared memory, the block copies it back out, and the host compares it
 * byte for byte. Skipped where the device or the build has no TDM.
 ************************************************************************/

#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "nccl.h"
#include "nccl_device.h"
#include "cuda_runtime.h"

#include "staging_types.h"
#include "staging_primitives.cuh"

namespace {

constexpr int kMaxTileBytes = 64 * 1024;
constexpr int kSmemPad = 256;
constexpr int kThreads = 256;

__global__ void tdmTileLoadKernel(const char* src, char* dst, size_t bytes, int smem_offset, int* tdm_compiled) {
  extern __shared__ char smem[];
  char* tile = smem + smem_offset;
  if (threadIdx.x == 0) {
    *tdm_compiled = STAGING_TDM_AVAILABLE;
  }
  for (size_t i = threadIdx.x; i < (size_t)kMaxTileBytes + kSmemPad; i += blockDim.x) {
    smem[i] = (char)0xA5;
  }
  __syncthreads();
  if (threadIdx.x / warpSize == 0) {
    staging_tdm_load_tile(tile, src, bytes);
  }
  __threadfence_block();
  __syncthreads();
  for (size_t i = threadIdx.x; i < bytes + 2 * kSmemPad && i < (size_t)kMaxTileBytes + kSmemPad; i += blockDim.x) {
    dst[i] = smem[i];
  }
}

bool deviceHasTdm(int dev) {
#if STAGING_TDM_HOST_AVAILABLE
  return tdm::IsTdmCopySupported(dev);
#else
  (void)dev;
  return false;
#endif
}

class PipeTdmTileTest : public ::testing::Test {
protected:
  void SetUp() override {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) GTEST_SKIP() << "no GPU";
    ASSERT_EQ(cudaSuccess, cudaSetDevice(0));
    if (!deviceHasTdm(0)) GTEST_SKIP() << "device 0 or this build has no Tensor Data Mover";
    ASSERT_EQ(cudaSuccess, cudaFuncSetAttribute(reinterpret_cast<const void*>(tdmTileLoadKernel),
                                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                kMaxTileBytes + kSmemPad));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&dst, kMaxTileBytes + kSmemPad));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&flag, sizeof(int)));
  }
  void TearDown() override {
    if (dst) (void)cudaFree(dst);
    if (flag) (void)cudaFree(flag);
  }

  /* Loads `bytes` from src_dev + src_offset into the tile at smem_offset and
   * checks the tile and the guard bytes around it. */
  void checkLoad(int src_dev, size_t bytes, size_t src_offset, int smem_offset) {
    SCOPED_TRACE(testing::Message() << "src_dev=" << src_dev << " bytes=" << bytes << " src_offset=" << src_offset
                                    << " smem_offset=" << smem_offset);
    const size_t src_bytes = bytes + src_offset + 64;
    std::vector<char> pattern(src_bytes);
    for (size_t i = 0; i < src_bytes; i++) pattern[i] = (char)((i * 131 + 7) & 0xff);

    char* src = nullptr;
    ASSERT_EQ(cudaSuccess, cudaSetDevice(src_dev));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&src, src_bytes));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(src, pattern.data(), src_bytes, cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaSetDevice(0));

    tdmTileLoadKernel<<<1, kThreads, kMaxTileBytes + kSmemPad>>>(src + src_offset, dst, bytes, smem_offset, flag);
    ASSERT_EQ(cudaSuccess, cudaGetLastError());
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

    int tdm_compiled = 0;
    ASSERT_EQ(cudaSuccess, cudaMemcpy(&tdm_compiled, flag, sizeof(int), cudaMemcpyDeviceToHost));
    ASSERT_EQ(1, tdm_compiled) << "host reports TDM but the device pass compiled it out";

    std::vector<char> out(kMaxTileBytes + kSmemPad);
    ASSERT_EQ(cudaSuccess, cudaMemcpy(out.data(), dst, out.size(), cudaMemcpyDeviceToHost));
    for (int i = 0; i < smem_offset; i++) ASSERT_EQ((char)0xA5, out[i]) << "guard before tile at " << i;
    for (size_t i = 0; i < bytes; i++) {
      ASSERT_EQ(pattern[src_offset + i], out[smem_offset + i]) << "tile byte " << i;
    }
    const size_t end = std::min(out.size(), smem_offset + bytes + (size_t)kSmemPad / 2);
    for (size_t i = smem_offset + bytes; i < end; i++) ASSERT_EQ((char)0xA5, out[i]) << "guard after tile at " << i;

    ASSERT_EQ(cudaSuccess, cudaSetDevice(src_dev));
    ASSERT_EQ(cudaSuccess, cudaFree(src));
    ASSERT_EQ(cudaSuccess, cudaSetDevice(0));
  }

  char* dst = nullptr;
  int* flag = nullptr;
};

/* PIPE tile sizes, a 16 B-unaligned tail (the CUDA path pads those), sub-row
 * and sub-line sizes, at aligned and unaligned source and tile offsets. */
TEST_F(PipeTdmTileTest, LocalSourceSizesAndOffsets) {
  const size_t sizes[] = {1, 6, 12, 15, 16, 127, 128, 255, 256, 257, 4096, 8 * 1024, 16 * 1024, 32 * 1024 - 3,
                          64 * 1024};
  const size_t src_offsets[] = {0, 1, 4, 100, 128};
  const int smem_offsets[] = {0, 16, 128};
  for (size_t bytes : sizes) {
    for (size_t so : src_offsets) {
      for (int mo : smem_offsets) {
        if (mo + bytes > (size_t)kMaxTileBytes) continue;
        checkLoad(0, bytes, so, mo);
        if (HasFatalFailure()) return;
      }
    }
  }
}

/* The LSA stage reads a peer GPU's staging window over P2P. */
TEST_F(PipeTdmTileTest, PeerSource) {
  int count = 0;
  ASSERT_EQ(cudaSuccess, cudaGetDeviceCount(&count));
  if (count < 2) GTEST_SKIP() << "needs two GPUs";
  int can_access = 0;
  ASSERT_EQ(cudaSuccess, cudaDeviceCanAccessPeer(&can_access, 0, 1));
  if (!can_access) GTEST_SKIP() << "device 0 cannot access device 1";
  cudaError_t err = cudaDeviceEnablePeerAccess(1, 0);
  ASSERT_TRUE(err == cudaSuccess || err == cudaErrorPeerAccessAlreadyEnabled);
  (void)cudaGetLastError();
  for (size_t bytes : {(size_t)12, (size_t)4096, (size_t)(64 * 1024 - 5), (size_t)(64 * 1024)}) {
    checkLoad(1, bytes, 3, 0);
    if (HasFatalFailure()) return;
  }
}

} // namespace
