/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */
#include <hip_test_common.hh>
#include <resource_guards.hh>
#include <hip/amd_detail/amd_gfx1250_TDM.h>

#include <algorithm>
#include <string>
#include <vector>

#if defined(__clang__) && defined(__HIP__)
typedef uint32_t v4u __attribute__((ext_vector_type(4)));
typedef uint32_t v8u __attribute__((ext_vector_type(8)));
__global__ void TDM_load_store_tester(const int* data, int* result, int sizex, int sizey) {
  if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_tensor_load_to_lds)) {
    __shared__ int shmem[10 * 10];
    auto* pShmem = static_cast<int*>(shmem);
    gfx1250_TDM_GROUP0 group0;
    group0.globalAddr((uintptr_t)data);
    group0.ldsAddr((uintptr_t)pShmem);

    gfx1250_TDM_GROUP1 group1;
    group1.dataSize(2);
    group1.tensorDim0(sizex);
    group1.tensorDim1(sizey);
    group1.tensorDim0Stride(sizex);
    group1.tensorDim1Stride(sizey);
    group1.tileDim0(sizex);
    group1.tileDim1(sizey);

    v4u v4u_zeros{0, 0, 0, 0};
    v8u v8u_zeros{0, 0, 0, 0, 0, 0, 0, 0};
    __builtin_amdgcn_tensor_load_to_lds(group0.m_bitfield, group1.m_bitfield, v4u_zeros, v4u_zeros,
                                        v8u_zeros, 0);
    __builtin_amdgcn_s_wait_tensorcnt(0);
    __syncthreads();

    // write back to global

    group0.globalAddr((uintptr_t)result);
    __builtin_amdgcn_tensor_store_from_lds(group0.m_bitfield, group1.m_bitfield, v4u_zeros,
                                           v4u_zeros, v8u_zeros, 0);
    __builtin_amdgcn_s_wait_tensorcnt(0);
  }
}

// General N-D (rank 2..5) load-to-LDS / store-from-LDS round trip. Rank is inferred by
// hardware from the highest nonzero tile_dim field, so unused dims (e2/e3/e4 for lower
// ranks) are simply left at their default-constructed zero value.
template <int Rank, int TotalElems>
__global__ void TDM_load_store_tester_nd(const int* data, int* result, int e0, int e1, int e2,
                                         int e3, int e4) {
  static_assert(Rank >= 2 && Rank <= 5, "Rank must be 2..5");
  if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_tensor_load_to_lds)) {
    __shared__ int shmem[TotalElems];
    auto* pShmem = static_cast<int*>(shmem);
    gfx1250_TDM_GROUP0 group0;
    group0.globalAddr((uintptr_t)data);
    group0.ldsAddr((uintptr_t)pShmem);

    gfx1250_TDM_GROUP1 group1;
    group1.dataSize(2);
    group1.tensorDim0(e0);
    group1.tensorDim1(e1);
    group1.tensorDim0Stride(e0);
    group1.tileDim0(e0);
    group1.tileDim1(e1);

    gfx1250_TDM_GROUP2 group2;
    gfx1250_TDM_GROUP3 group3;

    if constexpr (Rank >= 3) {
      group1.tensorDim1Stride((uint64_t)e0 * e1);
      group1.tileDim2(e2);
      group2.tensorDim2(e2);
    }
    if constexpr (Rank >= 4) {
      group2.tensorDim2Stride((uint64_t)e0 * e1 * e2);
      group2.tensorDim3(e3);
      group2.tileDim3(e3);
    }
    if constexpr (Rank >= 5) {
      group3.tensorDim3Stride((uint64_t)e0 * e1 * e2 * e3);
      group3.tensorDim4(e4);
      group3.tileDim4(e4);
    }

    v8u v8u_zeros{0, 0, 0, 0, 0, 0, 0, 0};
    __builtin_amdgcn_tensor_load_to_lds(group0.m_bitfield, group1.m_bitfield, group2.m_bitfield,
                                        group3.m_bitfield, v8u_zeros, 0);
    __builtin_amdgcn_s_wait_tensorcnt(0);
    __syncthreads();

    // write back to global

    group0.globalAddr((uintptr_t)result);
    __builtin_amdgcn_tensor_store_from_lds(group0.m_bitfield, group1.m_bitfield, group2.m_bitfield,
                                           group3.m_bitfield, v8u_zeros, 0);
    __builtin_amdgcn_s_wait_tensorcnt(0);
  }
}

// Gather mode: a 2D row gather where tile_dim1 is repurposed to hold the number of valid
// indices, and D2/D3 carry the index list instead of tensor_dim2/3/tile_dim3. In 16-bit
// index mode, up to 16 indices are packed two-per-dword (low half = even index, high half
// = odd index) across D2 (indices 0-7) and D3 (indices 8-15).
constexpr int kGatherNumRows = 8;
constexpr int kGatherRowWidth = 4;
constexpr int kGatherNumIndices = 16;
// Deliberately non-monotonic with repeats, to confirm gather doesn't require sorted or
// unique indices -- each source row (0..7) is visited exactly twice, in scrambled order.
constexpr uint16_t kGatherIndices[kGatherNumIndices] = {5, 0, 7, 2, 6, 3, 1, 4,
                                                        4, 1, 3, 6, 2, 7, 0, 5};

__global__ void TDM_gather_load_tester(const int* data, int* result) {
  if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_tensor_load_to_lds)) {
    __shared__ int shmem[kGatherNumIndices * kGatherRowWidth];
    auto* pShmem = static_cast<int*>(shmem);

    gfx1250_TDM_GROUP0 group0;
    group0.globalAddr((uintptr_t)data);
    group0.ldsAddr((uintptr_t)pShmem);
    group0.gatherMode(/*enable=*/1, /*value=*/0);  // enabled, 16-bit indices

    gfx1250_TDM_GROUP1 group1;
    group1.dataSize(2);
    group1.tensorDim0(kGatherRowWidth);  // row-width bound
    group1.tensorDim1(kGatherNumRows);   // row-index bound
    group1.tensorDim0Stride(kGatherRowWidth);
    group1.tileDim0(kGatherRowWidth);    // elements copied per gathered row
    group1.tileDim1(kGatherNumIndices);  // repurposed: number of valid indices

    // Use constant subscripts so kGatherIndices needs no device storage.
    gfx1250_TDM_GATHER_GROUP2_16BIT group2;
    group2.rowIndex(0, kGatherIndices[0]);
    group2.rowIndex(1, kGatherIndices[1]);
    group2.rowIndex(2, kGatherIndices[2]);
    group2.rowIndex(3, kGatherIndices[3]);
    group2.rowIndex(4, kGatherIndices[4]);
    group2.rowIndex(5, kGatherIndices[5]);
    group2.rowIndex(6, kGatherIndices[6]);
    group2.rowIndex(7, kGatherIndices[7]);

    gfx1250_TDM_GATHER_GROUP3_16BIT group3;
    group3.rowIndex(0, kGatherIndices[8]);
    group3.rowIndex(1, kGatherIndices[9]);
    group3.rowIndex(2, kGatherIndices[10]);
    group3.rowIndex(3, kGatherIndices[11]);
    group3.rowIndex(4, kGatherIndices[12]);
    group3.rowIndex(5, kGatherIndices[13]);
    group3.rowIndex(6, kGatherIndices[14]);
    group3.rowIndex(7, kGatherIndices[15]);

    v8u v8u_zeros{0, 0, 0, 0, 0, 0, 0, 0};
    __builtin_amdgcn_tensor_load_to_lds(group0.m_bitfield, group1.m_bitfield, group2.m_bitfield,
                                        group3.m_bitfield, v8u_zeros, 0);
    __builtin_amdgcn_s_wait_tensorcnt(0);
    __syncthreads();

    // Write the gathered rows back out densely via an ordinary (non-gather) store, so
    // verification is a plain host-side comparison against the expected gathered rows.
    gfx1250_TDM_GROUP0 store_group0;
    store_group0.globalAddr((uintptr_t)result);
    store_group0.ldsAddr((uintptr_t)pShmem);

    gfx1250_TDM_GROUP1 store_group1;
    store_group1.dataSize(2);
    store_group1.tensorDim0(kGatherRowWidth);
    store_group1.tensorDim1(kGatherNumIndices);
    store_group1.tensorDim0Stride(kGatherRowWidth);
    store_group1.tileDim0(kGatherRowWidth);
    store_group1.tileDim1(kGatherNumIndices);

    v4u v4u_zeros{0, 0, 0, 0};
    __builtin_amdgcn_tensor_store_from_lds(store_group0.m_bitfield, store_group1.m_bitfield,
                                           v4u_zeros, v4u_zeros, v8u_zeros, 0);
    __builtin_amdgcn_s_wait_tensorcnt(0);
  }
}

// Both D2 and D3 contain indices above the 16-bit limit to expose truncation.
constexpr uint32_t kWideIndices[] = {65537, 3, 65540, 1, 7, 65536, 2, 65539};
constexpr int kWideTensorRows = 65541;
constexpr int kWideTileRows = sizeof(kWideIndices) / sizeof(kWideIndices[0]);
constexpr int kWideTileElems = kWideTileRows * kGatherRowWidth;

template <bool Scatter> __global__ void TDM_copy_32bit_indices(const int* input, int* result) {
  if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_tensor_load_to_lds)) {
    __shared__ int shmem[kWideTileElems];

    gfx1250_TDM_GROUP0 group0;
    group0.globalAddr(reinterpret_cast<uintptr_t>(Scatter ? result : input));
    group0.ldsAddr(reinterpret_cast<uintptr_t>(shmem));
    group0.gatherMode(/*enable=*/1, /*value=*/1);  // 32-bit indices

    gfx1250_TDM_GROUP1 group1;
    group1.dataSize(2);
    group1.tensorDim0(kGatherRowWidth);
    group1.tensorDim1(kWideTensorRows);
    group1.tensorDim0Stride(kGatherRowWidth);
    group1.tileDim0(kGatherRowWidth);
    group1.tileDim1(kWideTileRows);

    gfx1250_TDM_GATHER_GROUP2_32BIT group2;
    group2.rowIndex(0, kWideIndices[0]);
    group2.rowIndex(1, kWideIndices[1]);
    group2.rowIndex(2, kWideIndices[2]);
    group2.rowIndex(3, kWideIndices[3]);

    gfx1250_TDM_GATHER_GROUP3_32BIT group3;
    group3.rowIndex(0, kWideIndices[4]);
    group3.rowIndex(1, kWideIndices[5]);
    group3.rowIndex(2, kWideIndices[6]);
    group3.rowIndex(3, kWideIndices[7]);

    // Use ordinary accesses on the other side of LDS to test one TDM operation at a time.
    if constexpr (Scatter) {
      shmem[threadIdx.x] = input[threadIdx.x];
      __syncthreads();
      __builtin_amdgcn_tensor_store_from_lds(group0.m_bitfield, group1.m_bitfield,
                                             group2.m_bitfield, group3.m_bitfield, v8u{}, 0);
      __builtin_amdgcn_s_wait_tensorcnt(0);
    } else {
      __builtin_amdgcn_tensor_load_to_lds(group0.m_bitfield, group1.m_bitfield, group2.m_bitfield,
                                          group3.m_bitfield, v8u{}, 0);
      __builtin_amdgcn_s_wait_tensorcnt(0);
      __syncthreads();
      result[threadIdx.x] = shmem[threadIdx.x];
    }
  }
}

// Verifies that stride setters spanning the 48-bit lo/hi split (GROUP1's dim0/dim1
// strides, GROUP2's dim2 stride, GROUP3's dim3 stride) pack their upper bits into the
// correct SGPR without disturbing neighboring bitfields. Writes the raw SGPR words back
// to global memory instead of issuing a real TDM op, since exercising the upper stride
// bits with an actual transfer would require allocations spanning that address range.
__global__ void TDM_stride_encoding_tester(uint32_t* out, uint64_t dim0_stride,
                                           uint64_t dim1_stride, uint64_t dim2_stride,
                                           uint64_t dim3_stride) {
  // Note: gfx1250-strict is a separate processor; processor_is("gfx1250") is NOT true
  // for the gfx1250-strict target, so it must be listed explicitly.
  if (__builtin_amdgcn_processor_is("gfx1250") ||
      __builtin_amdgcn_processor_is("gfx1250-strict")) {
    gfx1250_TDM_GROUP1 group1;
    group1.tensorDim0Stride(dim0_stride);
    group1.tensorDim1Stride(dim1_stride);

    gfx1250_TDM_GROUP2 group2;
    group2.tensorDim2Stride(dim2_stride);

    gfx1250_TDM_GROUP3 group3;
    group3.tensorDim3Stride(dim3_stride);

    for (int i = 0; i < 8; ++i) out[i] = group1.m_bitfield[i];
    for (int i = 0; i < 4; ++i) out[8 + i] = group2.m_bitfield[i];
    for (int i = 0; i < 4; ++i) out[12 + i] = group3.m_bitfield[i];
  }
}

static bool IsTDMCapable() {
#if HT_AMD
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDeviceProperties(&props, device));
  const std::string arch(props.gcnArchName);
  return arch.find("gfx1250") != std::string::npos || arch.find("gfx1251") != std::string::npos;
#else
  return false;
#endif
}

TEST_CASE("test_amd_gfx1250_TDM_2d") {
  if (!IsTDMCapable()) {
    HIP_SKIP_TEST("test_amd_gfx1250_TDM_2d requires gfx1250 or gfx1251");
    return;
  }
  constexpr int kAllocSize = 10 * 10;
  const auto alloc_size = kAllocSize * sizeof(int);

  LinearAllocGuard<int> input_dev(LinearAllocs::hipMalloc, alloc_size);
  LinearAllocGuard<int> input(LinearAllocs::hipHostMalloc, alloc_size);

  LinearAllocGuard<int> result_dev(LinearAllocs::hipMalloc, alloc_size);
  LinearAllocGuard<int> result(LinearAllocs::hipHostMalloc, alloc_size);
  HIP_CHECK(hipMemset(result_dev.ptr(), 0, alloc_size));

  for (int i = 0; i < kAllocSize; ++i) {
    input.ptr()[i] = i;
  }

  HIP_CHECK(hipMemcpy(input_dev.ptr(), input.ptr(), alloc_size, hipMemcpyHostToDevice));
  TDM_load_store_tester<<<1, 32>>>(input_dev.ptr(), result_dev.ptr(), 10, 10);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(result.ptr(), result_dev.ptr(), alloc_size, hipMemcpyDeviceToHost));

  for (int i = 0; i < kAllocSize; ++i) {
    REQUIRE(result.ptr()[i] == input.ptr()[i]);
  }
}

template <int Rank, int TotalElems> static void RunTdmNdTest(const char* test_name, int e0, int e1,
                                                             int e2 = 1, int e3 = 1, int e4 = 1) {
  if (!IsTDMCapable()) {
    HIP_SKIP_TEST((std::string(test_name) + " requires gfx1250 or gfx1251").c_str());
    return;
  }
  const auto alloc_size = TotalElems * sizeof(int);

  LinearAllocGuard<int> input_dev(LinearAllocs::hipMalloc, alloc_size);
  LinearAllocGuard<int> input(LinearAllocs::hipHostMalloc, alloc_size);

  LinearAllocGuard<int> result_dev(LinearAllocs::hipMalloc, alloc_size);
  LinearAllocGuard<int> result(LinearAllocs::hipHostMalloc, alloc_size);
  HIP_CHECK(hipMemset(result_dev.ptr(), 0, alloc_size));

  for (int i = 0; i < TotalElems; ++i) {
    input.ptr()[i] = i;
  }

  HIP_CHECK(hipMemcpy(input_dev.ptr(), input.ptr(), alloc_size, hipMemcpyHostToDevice));
  TDM_load_store_tester_nd<Rank, TotalElems>
      <<<1, 32>>>(input_dev.ptr(), result_dev.ptr(), e0, e1, e2, e3, e4);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(result.ptr(), result_dev.ptr(), alloc_size, hipMemcpyDeviceToHost));

  for (int i = 0; i < TotalElems; ++i) {
    REQUIRE(result.ptr()[i] == input.ptr()[i]);
  }
}

TEST_CASE("test_amd_gfx1250_TDM_3d") {
  RunTdmNdTest<3, 4 * 5 * 3>("test_amd_gfx1250_TDM_3d", 4, 5, 3);
}

TEST_CASE("test_amd_gfx1250_TDM_4d") {
  RunTdmNdTest<4, 3 * 4 * 2 * 5>("test_amd_gfx1250_TDM_4d", 3, 4, 2, 5);
}

TEST_CASE("test_amd_gfx1250_TDM_5d") {
  RunTdmNdTest<5, 2 * 3 * 2 * 2 * 3>("test_amd_gfx1250_TDM_5d", 2, 3, 2, 2, 3);
}

TEST_CASE("TDM_Gather_load_16bit_indices") {
  if (!IsTDMCapable()) {
    HIP_SKIP_TEST("TDM_Gather_load_16bit_indices requires gfx1250 or gfx1251");
    return;
  }

  constexpr int kSourceElems = kGatherNumRows * kGatherRowWidth;
  constexpr int kResultElems = kGatherNumIndices * kGatherRowWidth;

  LinearAllocGuard<int> input_dev(LinearAllocs::hipMalloc, kSourceElems * sizeof(int));
  LinearAllocGuard<int> input(LinearAllocs::hipHostMalloc, kSourceElems * sizeof(int));
  LinearAllocGuard<int> result_dev(LinearAllocs::hipMalloc, kResultElems * sizeof(int));
  LinearAllocGuard<int> result(LinearAllocs::hipHostMalloc, kResultElems * sizeof(int));
  HIP_CHECK(hipMemset(result_dev.ptr(), 0, kResultElems * sizeof(int)));

  for (int i = 0; i < kSourceElems; ++i) {
    input.ptr()[i] = i;
  }

  HIP_CHECK(
      hipMemcpy(input_dev.ptr(), input.ptr(), kSourceElems * sizeof(int), hipMemcpyHostToDevice));
  TDM_gather_load_tester<<<1, 32>>>(input_dev.ptr(), result_dev.ptr());
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(
      hipMemcpy(result.ptr(), result_dev.ptr(), kResultElems * sizeof(int), hipMemcpyDeviceToHost));

  for (int i = 0; i < kGatherNumIndices; ++i) {
    for (int c = 0; c < kGatherRowWidth; ++c) {
      REQUIRE(result.ptr()[i * kGatherRowWidth + c] == kGatherIndices[i] * kGatherRowWidth + c);
    }
  }
}

template <bool Scatter> static void RunTdm32BitIndexTest() {
  if (!IsTDMCapable()) {
    HIP_SKIP_TEST("32-bit TDM row index tests require gfx1250 or gfx1251");
    return;
  }

  constexpr int kTensorElems = kWideTensorRows * kGatherRowWidth;
  constexpr int kSourceElems = Scatter ? kWideTileElems : kTensorElems;
  constexpr int kResultElems = Scatter ? kTensorElems : kWideTileElems;
  LinearAllocGuard<int> input_dev(LinearAllocs::hipMalloc, kSourceElems * sizeof(int));
  LinearAllocGuard<int> result_dev(LinearAllocs::hipMalloc, kResultElems * sizeof(int));
  std::vector<int> input(kSourceElems);
  std::vector<int> result(kResultElems);
  std::vector<int> expected(kResultElems, -1);

  for (int i = 0; i < kSourceElems; ++i) {
    input[i] = i + 1;
  }
  for (int row = 0; row < kWideTileRows; ++row) {
    const int src_row = Scatter ? row : kWideIndices[row];
    const int dst_row = Scatter ? kWideIndices[row] : row;
    for (int col = 0; col < kGatherRowWidth; ++col) {
      expected[dst_row * kGatherRowWidth + col] = input[src_row * kGatherRowWidth + col];
    }
  }

  HIP_CHECK(
      hipMemcpy(input_dev.ptr(), input.data(), kSourceElems * sizeof(int), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(result_dev.ptr(), 0xFF, kResultElems * sizeof(int)));
  TDM_copy_32bit_indices<Scatter><<<1, kWideTileElems>>>(input_dev.ptr(), result_dev.ptr());
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipMemcpy(result.data(), result_dev.ptr(), kResultElems * sizeof(int),
                      hipMemcpyDeviceToHost));

  const auto mismatch = std::mismatch(expected.begin(), expected.end(), result.begin());
  CAPTURE(mismatch.first - expected.begin());
  REQUIRE(mismatch.first == expected.end());
}

HIP_TEST_CASE(TDM_Gather_load_32bit_indices) { RunTdm32BitIndexTest<false>(); }

HIP_TEST_CASE(TDM_Scatter_store_32bit_indices) { RunTdm32BitIndexTest<true>(); }

HIP_TEST_CASE(TDM_Stride_Encoding) {
  if (!IsTDMCapable()) {
    HIP_SKIP_TEST("TDM_Stride_Encoding requires gfx1250 or gfx1251");
    return;
  }

  // dim0/dim2/dim3 strides split as 32-bit lo + 16-bit hi: exceed UINT32_MAX so the hi
  // half is exercised. dim1 stride splits as 16-bit lo + 32-bit hi: exceed UINT16_MAX.
  constexpr uint64_t kDim0Stride = (uint64_t{0xBEEF} << 32) | 0xDEADBEEFu;
  constexpr uint64_t kDim1Stride = (uint64_t{0xDEADBEEF} << 16) | 0xCAFEu;
  constexpr uint64_t kDim2Stride = (uint64_t{0xABCD} << 32) | 0x12345678u;
  constexpr uint64_t kDim3Stride = (uint64_t{0x5678} << 32) | 0x9ABCDEF0u;

  constexpr int kOutWords = 16;
  const auto alloc_size = kOutWords * sizeof(uint32_t);
  LinearAllocGuard<uint32_t> out_dev(LinearAllocs::hipMalloc, alloc_size);
  LinearAllocGuard<uint32_t> out(LinearAllocs::hipHostMalloc, alloc_size);

  TDM_stride_encoding_tester<<<1, 1>>>(out_dev.ptr(), kDim0Stride, kDim1Stride, kDim2Stride,
                                       kDim3Stride);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(out.ptr(), out_dev.ptr(), alloc_size, hipMemcpyDeviceToHost));

  uint32_t expected[kOutWords] = {};
  // GROUP1 (D1): sgpr5 = dim0_stride_lo, sgpr6 = dim0_stride_hi | dim1_stride_lo<<16,
  // sgpr7 = dim1_stride_hi
  expected[5] = static_cast<uint32_t>(kDim0Stride & 0xFFFFFFFFu);
  expected[6] =
      static_cast<uint32_t>(((kDim0Stride >> 32) & 0xFFFFu) | ((kDim1Stride & 0xFFFFu) << 16));
  expected[7] = static_cast<uint32_t>(kDim1Stride >> 16);
  // GROUP2 (D2): sgpr2 = dim2_stride_lo, sgpr3 = dim2_stride_hi | tile_dim3(0)<<16
  expected[8 + 2] = static_cast<uint32_t>(kDim2Stride & 0xFFFFFFFFu);
  expected[8 + 3] = static_cast<uint32_t>((kDim2Stride >> 32) & 0xFFFFu);
  // GROUP3 (D3): sgpr0 = dim3_stride_lo, sgpr1 = dim3_stride_hi | tensor_dim4_lo(0)<<16
  expected[12 + 0] = static_cast<uint32_t>(kDim3Stride & 0xFFFFFFFFu);
  expected[12 + 1] = static_cast<uint32_t>((kDim3Stride >> 32) & 0xFFFFu);

  for (int i = 0; i < kOutWords; ++i) {
    REQUIRE(out.ptr()[i] == expected[i]);
  }
}
#endif  // #if defined(__clang__) && defined(__HIP__)
