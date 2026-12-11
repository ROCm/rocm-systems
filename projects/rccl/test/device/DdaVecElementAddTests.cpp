/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// vecElementAdd<T> adds a[k] + b[k] per element in memory order, bit-exact with a host reference.
// The fp8 adds (ddaLLAddPayload, ddaLL128AddWord, vecElementAdd) are instead checked against core
// RCCL's hadd2 / hadd2_b, so DDA and the core reduce kernels round the same way.
// ddaSetLLEpoch is checked across grid changes, so every launch reads one consistent epoch.
// ddaFloatToBf16Rne and ddaSumBf16LinesFp32 (the IPC one-shot bf16 sum) are checked against a host reference.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "DeviceTestBase.hpp"
#include "algorithms/dda/device/CollCommon.h"
#include "algorithms/dda/device/CollCommon_ll128.h"
#include "gtest/gtest.h"

namespace RcclUnitTesting {

namespace {

using dda::common::fp8e4m3;
using dda::common::fp8e5m2;

template <typename T>
__global__ void VecElementAddKernel(const uint4* a, const uint4* b, uint4* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = dda::common::vecElementAdd<T>(a[i], b[i]);
  }
}

constexpr uint32_t kFp8Pairs = 256 * 256;

struct Fp8AddMismatches {
  uint32_t llPayload;
  uint32_t ll128Word;
  uint32_t vec16B;
  uint32_t firstBadPair;
};

// Core RCCL's fp8 pair add, which converts two lanes per instruction and so shares no conversion
// with the pk8 add DDA uses. The pair's second element is zero.
template <typename Tag>
__device__ uint8_t CoreFp8Add(uint8_t a, uint8_t b) {
  if constexpr (std::is_same<Tag, fp8e4m3>::value) {
    return static_cast<uint8_t>(hadd2(a, b) & 0xff);
  } else {
    return static_cast<uint8_t>(hadd2_b(a, b) & 0xff);
  }
}

// Places pair p in each of the Lanes byte lanes in turn, with unrelated pairs in the other lanes so a
// lane that leaks into another shows up too, and counts lanes where `add` disagrees with CoreFp8Add.
template <typename Tag, int Lanes, typename Add>
__device__ void CheckFp8Lanes(uint32_t p, uint32_t salt, Add add, uint32_t* mismatches, uint32_t* firstBadPair) {
  for (int lane = 0; lane < Lanes; ++lane) {
    uint8_t a[Lanes], b[Lanes], expected[Lanes], sum[Lanes];
    for (int k = 0; k < Lanes; ++k) {
      const uint32_t q = (k == lane) ? p : ((p * 2654435761u + k * salt) & 0xffff);
      a[k] = q & 0xff;
      b[k] = q >> 8;
      expected[k] = CoreFp8Add<Tag>(a[k], b[k]);
    }
    add(a, b, sum);
    for (int k = 0; k < Lanes; ++k) {
      if (sum[k] != expected[k]) {
        atomicAdd(mismatches, 1u);
        atomicCAS(firstBadPair, 0xffffffffu, p);
      }
    }
  }
}

// One thread per (a, b) byte pair, through each width DDA adds fp8 at: an LL packet's two payload
// dwords, an LL128 word, and a 16B vector. Templated on the tag rather than rccl_float8, which names
// different types in the host and gfx942 device passes.
template <typename Tag>
__global__ void Fp8AddMatchesCoreKernel(Fp8AddMismatches* out) {
  const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= kFp8Pairs) {
    return;
  }
  CheckFp8Lanes<Tag, 8>(
    p, 40503u,
    [](const uint8_t* a, const uint8_t* b, uint8_t* sum) {
      uint32_t acc[2], d[2];
      __builtin_memcpy(acc, a, 8);
      __builtin_memcpy(d, b, 8);
      dda::common::ddaLLAddPayload<Tag>(acc[0], acc[1], d[0], d[1]);
      __builtin_memcpy(sum, acc, 8);
    },
    &out->llPayload, &out->firstBadPair);
  CheckFp8Lanes<Tag, 8>(
    p, 3266489917u,
    [](const uint8_t* a, const uint8_t* b, uint8_t* sum) {
      uint64_t wa, wb;
      __builtin_memcpy(&wa, a, 8);
      __builtin_memcpy(&wb, b, 8);
      const uint64_t s = dda::common::ddaLL128AddWord<Tag>(wa, wb);
      __builtin_memcpy(sum, &s, 8);
    },
    &out->ll128Word, &out->firstBadPair);
  CheckFp8Lanes<Tag, 16>(
    p, 2246822519u,
    [](const uint8_t* a, const uint8_t* b, uint8_t* sum) {
      uint4 wa, wb;
      __builtin_memcpy(&wa, a, 16);
      __builtin_memcpy(&wb, b, 16);
      const uint4 s = dda::common::vecElementAdd<Tag>(wa, wb);
      __builtin_memcpy(sum, &s, 16);
    },
    &out->vec16B, &out->firstBadPair);
}

template <typename E>
struct VecAddCase {
  E a;
  E b;
  E expected;
};

uint32_t FloatBits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

float BitsToFloat(uint32_t u) {
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

bool IsHalfNan(uint16_t u) {
  return (u & 0x7C00u) == 0x7C00u && (u & 0x03FFu) != 0;
}

bool IsBf16Nan(uint16_t u) {
  return (u & 0x7F80u) == 0x7F80u && (u & 0x007Fu) != 0;
}

// fp32 sum rounded once to fp16; double rounding through fp32 is exact for fp16 since 24 >= 2 * 11 + 2.
uint16_t HalfAddRef(uint16_t a, uint16_t b) {
  _Float16 x;
  _Float16 y;
  std::memcpy(&x, &a, sizeof(x));
  std::memcpy(&y, &b, sizeof(y));
  const _Float16 r = static_cast<_Float16>(static_cast<float>(x) + static_cast<float>(y));
  uint16_t u;
  std::memcpy(&u, &r, sizeof(u));
  return u;
}

// fp32 sum rounded to bf16 with round-to-nearest-even, independent of the HIP bf16 library.
uint16_t Bf16AddRef(uint16_t a, uint16_t b) {
  const float s = BitsToFloat(static_cast<uint32_t>(a) << 16) + BitsToFloat(static_cast<uint32_t>(b) << 16);
  const uint32_t u = FloatBits(s);
  if (std::isnan(s)) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// fp32 to bf16 with round-to-nearest-even; NaN stays a quiet NaN.
uint16_t Bf16RneRef(float f) {
  const uint32_t u = FloatBits(f);
  if (std::isnan(f)) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// Deterministic bit patterns, so a failure reproduces exactly.
template <typename E>
std::vector<E> PseudoRandomBits(size_t n, uint32_t seed) {
  std::vector<E> v(n);
  uint32_t state = seed;
  for (size_t i = 0; i < n; ++i) {
    state = state * 1664525u + 1013904223u;
    v[i] = static_cast<E>(state >> (32 - 8 * sizeof(E)));
  }
  return v;
}

// Same prologue and epilogue as the LL kernels, with the 2-D flat block id the fabric kernels use.
__global__ void LLEpochKernel(uint32_t* epochDev, int epochLen, uint32_t* out) {
  const int flatBlockId = blockIdx.x * gridDim.y + blockIdx.y;
  const int total = gridDim.x * gridDim.y;
  const uint32_t flag = dda::common::ddaGetLLEpochInc(epochDev, flatBlockId, 1);
  if (threadIdx.x == 0) out[flatBlockId] = flag;
  dda::common::ddaSetLLEpoch(epochDev, epochLen, flatBlockId, total, flag);
}

__global__ void FloatToBf16RneKernel(const uint32_t* in, uint32_t* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = dda::common::ddaFloatToBf16Rne(__uint_as_float(in[i]));
  }
}

// lines holds kSumRanks lines per sum, rank-major within a sum.
constexpr int kSumRanks = 8;
__global__ void SumBf16LinesKernel(const uint4* lines, uint4* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    uint4 vals[kSumRanks];
    for (int r = 0; r < kSumRanks; ++r) {
      vals[r] = lines[i * kSumRanks + r];
    }
    out[i] = dda::common::ddaSumBf16LinesFp32<kSumRanks>(vals);
  }
}

constexpr int kLLEpochMaxGrid = 8;
constexpr int kLLEpochPad = 16;

} // namespace

class DdaVecElementAdd : public DeviceTestBase {
protected:
  // Runs vecElementAdd<T> over element arrays a and b viewed as uint4, zero-padding the shorter one and the tail.
  template <typename T, typename E>
  std::vector<E> Run(const std::vector<E>& a, const std::vector<E>& b) {
    static_assert(sizeof(T) == sizeof(E), "element storage must match T");
    constexpr size_t kPerVec = sizeof(uint4) / sizeof(E);
    const size_t nElems = std::max(a.size(), b.size());
    const size_t nVec = (nElems + kPerVec - 1) / kPerVec;
    std::vector<uint4> ha(nVec, uint4{0, 0, 0, 0});
    std::vector<uint4> hb(nVec, uint4{0, 0, 0, 0});
    std::memcpy(ha.data(), a.data(), a.size() * sizeof(E));
    std::memcpy(hb.data(), b.data(), b.size() * sizeof(E));

    DeviceBuffer<uint4> dA(nVec);
    DeviceBuffer<uint4> dB(nVec);
    DeviceBuffer<uint4> dOut(nVec);
    dA.copyFrom(ha);
    dB.copyFrom(hb);
    dOut.zero();
    const int n = static_cast<int>(nVec);
    VecElementAddKernel<T><<<gridFor(nVec), kDefaultBlockSize>>>(dA.ptr, dB.ptr, dOut.ptr, n);
    syncAndCheck();

    const std::vector<uint4> hOut = dOut.copyTo();
    std::vector<E> out(nElems);
    std::memcpy(out.data(), hOut.data(), nElems * sizeof(E));
    return out;
  }

  template <typename T, typename E>
  void ExpectCases(const std::vector<VecAddCase<E>>& cases) {
    std::vector<E> a;
    std::vector<E> b;
    for (const auto& c : cases) {
      a.push_back(c.a);
      b.push_back(c.b);
    }
    const std::vector<E> out = Run<T>(a, b);
    for (size_t i = 0; i < cases.size(); ++i) {
      EXPECT_EQ(out[i], cases[i].expected)
        << std::hex << "element " << std::dec << i << " a=0x" << std::hex << +cases[i].a << " b=0x" << +cases[i].b;
    }
  }

  // DDA admits fp8 only on gfx1250; elsewhere its fp8 add traps.
  template <typename Tag>
  void ExpectFp8MatchesCoreForAllPairs() {
    if (!isGfx1250()) {
      GTEST_SKIP() << "DDA fp8 requires gfx1250";
    }
    DeviceBuffer<Fp8AddMismatches> d(1);
    d.upload(Fp8AddMismatches{0, 0, 0, 0xffffffffu});
    Fp8AddMatchesCoreKernel<Tag><<<gridFor(kFp8Pairs), kDefaultBlockSize>>>(d.ptr);
    syncAndCheck();
    const Fp8AddMismatches h = d.download();
    EXPECT_EQ(h.llPayload, 0u) << "ddaLLAddPayload; first mismatching (a, b) pair 0x" << std::hex << h.firstBadPair;
    EXPECT_EQ(h.ll128Word, 0u) << "ddaLL128AddWord; first mismatching (a, b) pair 0x" << std::hex << h.firstBadPair;
    EXPECT_EQ(h.vec16B, 0u) << "vecElementAdd; first mismatching (a, b) pair 0x" << std::hex << h.firstBadPair;
  }
};

TEST_F(DdaVecElementAdd, FloatCraftedLanes) {
  const float kInf = std::numeric_limits<float>::infinity();
  // The last pair is the 2^24 + 1 tie, which rounds to even.
  const std::vector<std::pair<float, float>> in = {{1.0f, 2.0f},    {0.0f, -0.0f}, {-0.0f, -0.0f}, {kInf, 1.0f},
                                                   {1e30f, -1e30f}, {0.5f, 0.25f}, {-3.0f, 1.0f},  {16777216.0f, 1.0f}};
  const std::vector<float> expected = {3.0f, 0.0f, -0.0f, kInf, 0.0f, 0.75f, -2.0f, 16777216.0f};
  std::vector<VecAddCase<uint32_t>> cases;
  for (size_t i = 0; i < in.size(); ++i) {
    cases.push_back({FloatBits(in[i].first), FloatBits(in[i].second), FloatBits(expected[i])});
  }
  ExpectCases<float>(cases);
}

TEST_F(DdaVecElementAdd, FloatMatchesHostReference) {
  const auto a = PseudoRandomBits<uint32_t>(4096, 1);
  const auto b = PseudoRandomBits<uint32_t>(4096, 2);
  const auto out = Run<float>(a, b);
  for (size_t i = 0; i < a.size(); ++i) {
    const float ref = BitsToFloat(a[i]) + BitsToFloat(b[i]);
    if (std::isnan(ref)) {
      ASSERT_TRUE(std::isnan(BitsToFloat(out[i]))) << "element " << i;
    } else {
      ASSERT_EQ(out[i], FloatBits(ref)) << "element " << i;
    }
  }
}

TEST_F(DdaVecElementAdd, HalfCraftedLanes) {
  ExpectCases<half, uint16_t>({
    {0x3C00, 0x4000, 0x4200},  // 1 + 2 = 3
    {0x4400, 0x3C00, 0x4500},  // 4 + 1 = 5
    {0x0000, 0x8000, 0x0000},  // +0 + -0 = +0
    {0x8000, 0x8000, 0x8000},  // -0 + -0 = -0
    {0x7C00, 0x3C00, 0x7C00},  // inf + 1 = inf
    {0x0001, 0x0001, 0x0002},  // smallest subnormals
    {0x03FF, 0x0001, 0x0400},  // largest subnormal carries into the smallest normal
    {0x6800, 0x3C00, 0x6800},  // 2048 + 1 ties to even 2048
    {0x6801, 0x3C00, 0x6802},  // 2050 + 1 ties to even 2052
    {0x7BFF, 0x5000, 0x7C00},  // 65504 + 32 overflows to inf
    {0xC000, 0x3C00, 0xBC00},  // -2 + 1 = -1
  });
}

TEST_F(DdaVecElementAdd, HalfMatchesHostReference) {
  const auto a = PseudoRandomBits<uint16_t>(8192, 3);
  const auto b = PseudoRandomBits<uint16_t>(8192, 4);
  const auto out = Run<half>(a, b);
  for (size_t i = 0; i < a.size(); ++i) {
    const uint16_t ref = HalfAddRef(a[i], b[i]);
    if (IsHalfNan(ref)) {
      ASSERT_TRUE(IsHalfNan(out[i])) << "element " << i;
    } else {
      ASSERT_EQ(out[i], ref) << std::hex << "element " << std::dec << i << " a=0x" << std::hex << a[i] << " b=0x"
                             << b[i];
    }
  }
}

TEST_F(DdaVecElementAdd, Bf16CraftedLanes) {
  ExpectCases<bf16, uint16_t>({
    {0x3F80, 0x4000, 0x4040},  // 1 + 2 = 3
    {0x4080, 0x3F80, 0x40A0},  // 4 + 1 = 5
    {0x0000, 0x8000, 0x0000},  // +0 + -0 = +0
    {0x8000, 0x8000, 0x8000},  // -0 + -0 = -0
    {0x7F80, 0x3F80, 0x7F80},  // inf + 1 = inf
    {0x3F80, 0x3B80, 0x3F80},  // 1 + 2^-8 ties to even 1
    {0x3F81, 0x3B80, 0x3F82},  // (1 + 2^-7) + 2^-8 ties to even 1 + 2^-6; truncation gives 0x3F81
    {0x3F80, 0x3BC0, 0x3F81},  // 1 + 1.5 * 2^-8 is above the half ulp and rounds up
    {0x4780, 0x4780, 0x4800},  // 65536 + 65536 keeps bf16's 8-bit exponent; fp16 would overflow
    {0x7F7F, 0x7F7F, 0x7F80},  // max finite doubled overflows to inf
    {0xC000, 0x3F80, 0xBF80},  // -2 + 1 = -1
  });
}

TEST_F(DdaVecElementAdd, Bf16MatchesHostReference) {
  const auto a = PseudoRandomBits<uint16_t>(8192, 5);
  const auto b = PseudoRandomBits<uint16_t>(8192, 6);
  const auto out = Run<bf16>(a, b);
  for (size_t i = 0; i < a.size(); ++i) {
    const uint16_t ref = Bf16AddRef(a[i], b[i]);
    if (IsBf16Nan(ref)) {
      ASSERT_TRUE(IsBf16Nan(out[i])) << "element " << i;
    } else {
      ASSERT_EQ(out[i], ref) << std::hex << "element " << std::dec << i << " a=0x" << std::hex << a[i] << " b=0x"
                             << b[i];
    }
  }
}

TEST_F(DdaVecElementAdd, Fp8E4m3MatchesCoreForAllPairs) {
  ExpectFp8MatchesCoreForAllPairs<fp8e4m3>();
}

TEST_F(DdaVecElementAdd, Fp8E5m2MatchesCoreForAllPairs) {
  ExpectFp8MatchesCoreForAllPairs<fp8e5m2>();
}

// Every cell in [0, epochLen) must hold the new flag after each launch, whatever the grid and block size.
TEST_F(DdaVecElementAdd, LLEpochAllCellsSetAcrossGridChanges) {
  struct Launch { dim3 grid; int block; };
  const Launch launches[] = {
      {dim3(1), 64}, {dim3(3), 64}, {dim3(1), 256}, {dim3(5), 128}, {dim3(2, 3), 64}, {dim3(2), 64}};
  for (int epochLen : {1, 200, 1152}) {
    SCOPED_TRACE(testing::Message() << "epochLen=" << epochLen);
    const size_t cells = epochLen + kLLEpochPad;
    DeviceBuffer<uint32_t> epoch(cells);
    DeviceBuffer<uint32_t> out(kLLEpochMaxGrid);
    ASSERT_NO_FATAL_FAILURE(epoch.zero());

    uint32_t prevFlag = 0;
    for (const Launch& l : launches) {
      const int nBlocks = static_cast<int>(l.grid.x * l.grid.y);
      SCOPED_TRACE(testing::Message() << "grid=" << l.grid.x << "x" << l.grid.y << " block=" << l.block);
      ASSERT_NO_FATAL_FAILURE(out.zero());
      LLEpochKernel<<<l.grid, l.block>>>(epoch.ptr, epochLen, out.ptr);
      ASSERT_NO_FATAL_FAILURE(syncAndCheck());

      const std::vector<uint32_t> flags = out.copyTo();
      const uint32_t flag = prevFlag + 1;
      // Blocks whose epoch cell lies outside [0, epochLen) read a cell nobody maintains.
      for (int b = 0; b < nBlocks && b < epochLen; ++b) {
        EXPECT_EQ(flags[b], flag) << "block " << b;
      }
      const std::vector<uint32_t> cellsHost = epoch.copyTo();
      for (int e = 0; e < epochLen; ++e) {
        ASSERT_EQ(cellsHost[e], flag) << "epoch cell " << e;
      }
      for (size_t e = epochLen; e < cells; ++e) {
        ASSERT_EQ(cellsHost[e], 0u) << "cell " << e << " beyond epochLen was written";
      }
      prevFlag = flag;
    }
  }
}

// Every bf16-rounding class: each upper half with low halves below, at, just above and far above the tie.
TEST_F(DdaVecElementAdd, FloatToBf16RneMatchesHostForEveryUpperHalf) {
  const uint32_t lows[] = {0x0000u, 0x7FFFu, 0x8000u, 0x8001u, 0xFFFFu};
  std::vector<uint32_t> in;
  for (uint32_t hi = 0; hi < 0x10000u; ++hi) {
    for (uint32_t lo : lows) {
      in.push_back(hi << 16 | lo);
    }
  }
  DeviceBuffer<uint32_t> dIn(in.size());
  DeviceBuffer<uint32_t> dOut(in.size());
  dIn.copyFrom(in);
  const int n = static_cast<int>(in.size());
  FloatToBf16RneKernel<<<gridFor(in.size()), kDefaultBlockSize>>>(dIn.ptr, dOut.ptr, n);
  syncAndCheck();
  const std::vector<uint32_t> out = dOut.copyTo();
  for (size_t i = 0; i < in.size(); ++i) {
    ASSERT_EQ(out[i], Bf16RneRef(BitsToFloat(in[i]))) << std::hex << "input 0x" << in[i];
  }
}

// Eight lines summed in rank order in fp32 and rounded once, lane by lane; crafted lanes where a bf16 round after
// every add gives other bits, then pseudo-random lanes.
TEST_F(DdaVecElementAdd, Bf16SumOfEightLinesRoundsOnce) {
  constexpr int kLanes = 8;  // bf16 per uint4
  const uint16_t kOne = 0x3F80, kTiny = 0x3B80, kNan = 0x7FC1, kMax = 0x7F7F;
  const std::vector<std::vector<uint16_t>> crafted = {
    {kOne, kTiny, kTiny, kTiny, kTiny, kTiny, kTiny, kTiny},  // 1 + 7 * 2^-8: per-add rounding stays at 1
    {kOne, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000},
    {kMax, 0x7B00, 0xFF7F, 0, 0, 0, 0, 0},  // max + half an ulp: fp32 stays finite and returns 2^119, bf16 ties to inf
    {kNan, kOne, kOne, kOne, kOne, kOne, kOne, kOne},
    {0x7F80, 0xFF80, 0, 0, 0, 0, 0, 0},  // inf - inf
    {0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001},  // subnormals
  };
  const size_t nSums = 1024;
  std::vector<uint16_t> elems(nSums * kSumRanks * kLanes);
  const auto random = PseudoRandomBits<uint16_t>(elems.size(), 7);
  for (size_t s = 0; s < nSums; ++s) {
    for (int r = 0; r < kSumRanks; ++r) {
      for (int k = 0; k < kLanes; ++k) {
        const size_t e = (s * kSumRanks + r) * kLanes + k;
        const size_t c = s * kLanes + k;
        // Random lanes with a narrow exponent spread, so the sums are not all dominated by one term.
        elems[e] = c < crafted.size() ? crafted[c][r] : static_cast<uint16_t>((random[e] & 0x807Fu) | 0x3C00u);
      }
    }
  }
  std::vector<uint4> lines(nSums * kSumRanks);
  std::memcpy(lines.data(), elems.data(), elems.size() * sizeof(uint16_t));
  DeviceBuffer<uint4> dLines(lines.size());
  DeviceBuffer<uint4> dOut(nSums);
  dLines.copyFrom(lines);
  SumBf16LinesKernel<<<gridFor(nSums), kDefaultBlockSize>>>(dLines.ptr, dOut.ptr, static_cast<int>(nSums));
  syncAndCheck();
  const std::vector<uint4> hOut = dOut.copyTo();
  std::vector<uint16_t> out(nSums * kLanes);
  std::memcpy(out.data(), hOut.data(), out.size() * sizeof(uint16_t));
  size_t perAddDiffers = 0;
  for (size_t s = 0; s < nSums; ++s) {
    for (int k = 0; k < kLanes; ++k) {
      float sum = 0.0f;
      uint16_t perAdd = 0;
      for (int r = 0; r < kSumRanks; ++r) {
        const uint16_t x = elems[(s * kSumRanks + r) * kLanes + k];
        sum += BitsToFloat(static_cast<uint32_t>(x) << 16);
        perAdd = Bf16AddRef(perAdd, x);
      }
      const uint16_t want = Bf16RneRef(sum);
      const uint16_t got = out[s * kLanes + k];
      perAddDiffers += perAdd != want;
      if (IsBf16Nan(want)) {
        ASSERT_TRUE(IsBf16Nan(got)) << "sum " << s << " lane " << k;
      } else {
        ASSERT_EQ(got, want) << std::hex << "sum " << std::dec << s << " lane " << k << " got 0x" << std::hex << got;
      }
    }
  }
  // The inputs must tell one rounding from a rounding after every add.
  EXPECT_GT(perAddDiffers, out.size() / 8);
}

} // namespace RcclUnitTesting
