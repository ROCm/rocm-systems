/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Flow reduction policy (NCCL 2.32.6, "Flow: make reduction operations an explicit policy"): a Flow processor takes
// its reductions from the FlowOps object passed to its constructor. Simple calls
// ops.reduceCopy<T, RedOp, MaxSrcs, MaxDsts>(...), LL and LL128 call ops.reducePacked(redOp, a, b), and Genk passes
// ncclGenkFlowOps (general/flow_reduce.cuh). The Genk collectives are not built for AMD, so these tests call the
// policy directly and run processors of the Genk consumers' types on a window that loops back to rank 0: one
// process() sends the first operand into the FIFO, and a second receives it and reduces it with the second operand.

#ifndef __CUDACC_EXTENDED_LAMBDA__
#define __CUDACC_EXTENDED_LAMBDA__ 1
#endif
// Gives this TU its own ncclShmem definition, as each shard of librccl's device-linker build has.
#ifndef RCCL_DEVICE_LINKER
#define RCCL_DEVICE_LINKER
#endif

#include "DeviceTestBase.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

// Same order as genk.cuh: the device API before the legacy kernel headers.
#include "sym_kernels.h"
#include "common_kernel.h"
#include "general/flow_reduce.h" // hipified from flow_reduce.cuh

namespace RcclUnitTesting
{
namespace
{

enum : int { kI8, kU8, kI32, kU32, kI64, kU64, kF16, kF32, kF64, kBf16, kF8e4m3, kF8e5m2 };
enum : int { kOpSum, kOpProd, kOpMinMax, kOpPreMulSum, kOpSumPostDiv, kOpCopy };

const char* const kTypeNames[] = {"i8", "u8", "i32", "u32", "i64", "u64", "f16", "f32", "f64", "bf16", "f8e4m3", "f8e5m2"};

// rccl_float8 / rccl_bfloat8 name different types in the host and device passes, so kernels are templated on these
// tags and name the element type inside the body (see TestFp8Reduce.cpp).
template<int Ty> struct PolicyElt;
template<> struct PolicyElt<kI8>     { using type = int8_t; };
template<> struct PolicyElt<kU8>     { using type = uint8_t; };
template<> struct PolicyElt<kI32>    { using type = int32_t; };
template<> struct PolicyElt<kU32>    { using type = uint32_t; };
template<> struct PolicyElt<kI64>    { using type = int64_t; };
template<> struct PolicyElt<kU64>    { using type = uint64_t; };
template<> struct PolicyElt<kF16>    { using type = half; };
template<> struct PolicyElt<kF32>    { using type = float; };
template<> struct PolicyElt<kF64>    { using type = double; };
template<> struct PolicyElt<kBf16>   { using type = hip_bfloat16; };
template<> struct PolicyElt<kF8e4m3> { using type = rccl_float8; };
template<> struct PolicyElt<kF8e5m2> { using type = rccl_bfloat8; };

template<int Op, typename T> struct PolicyRed;
template<typename T> struct PolicyRed<kOpSum, T>        { using type = FuncSum<T>; };
template<typename T> struct PolicyRed<kOpProd, T>       { using type = FuncProd<T>; };
template<typename T> struct PolicyRed<kOpMinMax, T>     { using type = FuncMinMax<T>; };
template<typename T> struct PolicyRed<kOpPreMulSum, T>  { using type = FuncPreMulSum<T>; };
template<typename T> struct PolicyRed<kOpSumPostDiv, T> { using type = FuncSumPostDiv<T>; };
template<typename T> struct PolicyRed<kOpCopy, T>       { using type = FuncCopy<T>; };

template<int Ty> using EltT = typename PolicyElt<Ty>::type;
template<int Op, int Ty> using RedT = typename PolicyRed<Op, EltT<Ty>>::type;
template<int Ty> constexpr bool kIsFp8 = Ty == kF8e4m3 || Ty == kF8e5m2;

constexpr int kLanes = 512;
// Odd, so LL ends on a partial line for every element size.
constexpr int kProcessElts = kLanes - 3;
constexpr int kWorkerWarps = 2;
// ncclFlowFifoSlots; spelled out so the file also builds where it is still called ncclFlowCreditSlots.
constexpr int kFifoSlots = 8;
constexpr size_t kStepSize = 8192;
// Backend mask of the Genk consumers' processors outside Windows builds.
constexpr unsigned kGenkMask = ncclGenkGinBackendMask;
constexpr int kRingMaxPeers = 1;
// ncclGenkTreeConnectionsPerPart: the Tree AllReduce processor's per-part capacity.
constexpr int kTreeMaxPeers = 3;
constexpr int kRingSimpleSlicesPerChunk = 2; // ncclGenkRingSlicesPerChunk
constexpr int kMaxRecordedCalls = 4;
constexpr int kRecordInts = 6;

// Mirrors enqueue.cc: flip the sign bit for signed integers and every bit for max.
template<int Ty>
uint64_t minMaxArg(bool isMax)
{
  int const nbits = 8 * sizeof(EltT<Ty>);
  uint64_t const allBits = ~uint64_t(0) >> (64 - nbits);
  uint64_t const signBit = allBits ^ (allBits >> 1);
  bool const isSigned = Ty == kI8 || Ty == kI32 || Ty == kI64;
  return (isSigned ? signBit : 0) ^ (isMax ? allBits : 0);
}

template<typename T>
uint64_t scalarArg(T x)
{
  uint64_t arg = 0;
  std::memcpy(&arg, &x, sizeof(x));
  return arg;
}

// ---- Policies supplied by the tests --------------------------------------------------------------------------

// Genk's adapter with RCCL's reduceCopy template order (Unroll, useAcc, RedFn, T, ..., PreOpSrcs, IntBytes,
// Pipeline). ncclGenkFlowOps::reduceCopy keeps NCCL's order and cannot be instantiated on AMD.
struct RcclOrderedFlowOps {
  template<typename T, typename RedOp, int MaxSrcs, int MaxDsts, typename SrcFn, typename DstFn>
  __device__ __forceinline__ void reduceCopy(int thread, int nThreads, int nSrcs, SrcFn const& srcFn, int nDsts,
                                             DstFn const& dstFn, RedOp const& redOp, int nElts) const
  {
    ::reduceCopy<ncclCollUnroll(), /*useAcc=*/0, RedOp, T, 0, 1, MaxSrcs, 0, 1, MaxDsts, /*PreOpSrcs=*/0, int,
                 /*Pipeline=*/0>(thread, nThreads, ncclGenkRedOpArg<RedOp>::get(redOp), /*postOp=*/false, nSrcs, srcFn,
                                 nDsts, dstFn, nElts, [] __device__() -> void* { return nullptr; });
  }
};

// Simple-only policy that records how the processor calls it. No default constructor: the processor must copy the
// caller's object.
struct RecordingFlowOps {
  int* log; // [0] = calls; then per call: MaxSrcs, MaxDsts, nSrcs, nDsts, nElts, tag
  int tag;

  RecordingFlowOps() = delete;
  __host__ __device__ RecordingFlowOps(int* log_, int tag_) : log(log_), tag(tag_) {}

  template<typename T, typename RedOp, int MaxSrcs, int MaxDsts, typename SrcFn, typename DstFn>
  __device__ void reduceCopy(int thread, int nThreads, int nSrcs, SrcFn const& srcFn, int nDsts, DstFn const& dstFn,
                             RedOp const& redOp, int nElts) const
  {
    if (thread == 0) {
      int const call = atomicAdd(log, 1);
      if (call < kMaxRecordedCalls) {
        int* const rec = log + 1 + call * kRecordInts;
        rec[0] = MaxSrcs;
        rec[1] = MaxDsts;
        rec[2] = nSrcs;
        rec[3] = nDsts;
        rec[4] = nElts;
        rec[5] = tag;
      }
    }
    for (int i = thread; i < nElts; i += nThreads) {
      BytePack<sizeof(T)> acc = toPack(srcFn(0)[i]);
      for (int s = 1; s < nSrcs; s++) acc = applyReduce(redOp, acc, toPack(srcFn(s)[i]));
      for (int d = 0; d < nDsts; d++) dstFn(d)[i] = fromPack<T>(acc);
    }
  }
};

// LL-only policy whose packed "reduction" is not any NCCL operator, so its result can only come from this object.
struct XorFlowOps {
  uint64_t salt;

  template<typename RedOp>
  __device__ uint64_t reducePacked(RedOp const&, uint64_t a, uint64_t b) const
  {
    return a ^ b ^ salt;
  }
};

static_assert(std::is_same<ncclLsaFlowProcessor<XorFlowOps, 1, 1, ncclFlowProtocolLL>,
                           ncclFlowProcessor<0, 1, 1, ncclFlowProtocolLL, XorFlowOps>>::value,
              "ncclLsaFlowProcessor takes the policy as its first parameter");

// ---- Kernels ---------------------------------------------------------------------------------------------------

template<int Ty, int Op>
__global__ void kGenkReducePacked(uint64_t const* a, uint64_t const* b, uint64_t* out, int nPacks, uint64_t opArg)
{
  RedT<Op, Ty> const redOp(opArg);
  ncclGenkFlowOps const ops{};
  for (int i = threadIdx.x; i < nPacks; i += blockDim.x) out[i] = ops.reducePacked(redOp, a[i], b[i]);
}

// One element at a time through the scalar reduce, the reference for fp8 (TestFp8Reduce.cpp checks it on all pairs).
template<int Ty, int Op>
__global__ void kScalarReduce(uint8_t const* a, uint8_t const* b, uint8_t* out, int n, uint64_t opArg)
{
  using T = EltT<Ty>;
  RedT<Op, Ty> const redOp(opArg);
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    BytePack<sizeof(T)> x, y;
    memcpy(&x, a + i * sizeof(T), sizeof(T));
    memcpy(&y, b + i * sizeof(T), sizeof(T));
    BytePack<sizeof(T)> const r = applyReduce(redOp, x, y);
    memcpy(out + i * sizeof(T), &r, sizeof(T));
  }
}

template<int Ty>
__global__ void kGenkRedOpArg(uint64_t opArg, uint64_t oppositeArg, uint64_t const* packs, uint64_t* out)
{
  using T = EltT<Ty>;
  FuncMinMax<T> const minMax(opArg);
  uint64_t const forwarded = ncclGenkRedOpArg<FuncMinMax<T>>::get(minMax);
  out[0] = forwarded;
  out[1] = ncclGenkRedOpArg<FuncSum<T>>::get(FuncSum<T>(opArg));
  out[2] = ncclGenkRedOpArg<FuncProd<T>>::get(FuncProd<T>(opArg));
  out[3] = ncclGenkRedOpArg<FuncCopy<T>>::get(FuncCopy<T>(opArg));
  // reduceCopy rebuilds the operator from the forwarded argument.
  out[4] = applyReduce(FuncMinMax<T>(forwarded), packs[0], packs[1]);
  out[5] = applyReduce(minMax, packs[0], packs[1]);
  out[6] = applyReduce(FuncMinMax<T>(oppositeArg), packs[0], packs[1]);
}

// Sends `a` to rank 0 through the FIFO, then receives it and reduces it with `b` (or copies it if b is null) into out.
template<unsigned Mask, int SlicesPerChunk, int MaxPeers, ncclFlowProtocol Protocol, int Ty, int Op, typename Ops>
__global__ void kSelfLoopProcessor(ncclDevComm comm, ncclFlowConfig<Mask> config, Ops ops, uint8_t const* a,
                                   uint8_t const* b, uint8_t* out, int nElts, uint64_t opArg)
{
  using T = EltT<Ty>;
  ncclCoopNamedBarrierInit();
  __shared__ ncclFlowShmem shmem;
  int const peers[1] = {0};
  ncclFlowProcessor<Mask, SlicesPerChunk, MaxPeers, Protocol, Ops> flow(ops, comm, config, peers, 1, peers, 1,
                                                                        /*channelId=*/0, kWorkerWarps, shmem);
  RedT<Op, Ty> const redOp(opArg);
  T* const first = (T*)a;
  T* const second = (T*)b;
  T* const result = (T*)out;
  flow.process(ncclFlowSend{}, ncclFlowNoRecv{}, ncclSymPtr<T>{}, ncclSymPtr<T>{},
               [=] __device__(int) -> T* { return first; }, 1, ncclFlowNullPtrFn<T>{}, 0, redOp, (size_t)nElts);
  flow.process(ncclFlowNoSend{}, ncclFlowRecv{}, ncclSymPtr<T>{}, ncclSymPtr<T>{},
               [=] __device__(int) -> T* { return second; }, second != nullptr ? 1 : 0,
               [=] __device__(int) -> T* { return result; }, 1, redOp, (size_t)nElts);
  flow.close();
}

// ---- Host reference --------------------------------------------------------------------------------------------

inline double toDouble(int8_t x) { return x; }
inline double toDouble(uint8_t x) { return x; }
inline double toDouble(int32_t x) { return x; }
inline double toDouble(uint32_t x) { return x; }
inline double toDouble(int64_t x) { return (double)x; }
inline double toDouble(uint64_t x) { return (double)x; }
inline double toDouble(float x) { return x; }
inline double toDouble(double x) { return x; }
inline double toDouble(half x) { return __half2float(x); }
inline double toDouble(hip_bfloat16 x) { return static_cast<float>(x); }

template<typename T> T fromDouble(double x) { return static_cast<T>(x); }
template<> half fromDouble<half>(double x) { return __float2half(static_cast<float>(x)); }
template<> hip_bfloat16 fromDouble<hip_bfloat16>(double x) { return hip_bfloat16(static_cast<float>(x)); }

template<typename T> double maxFinite() { return std::numeric_limits<T>::max(); }
template<> double maxFinite<half>() { return 65504.0; }
template<> double maxFinite<hip_bfloat16>() { return 3.0e38; }

// Integer arithmetic wraps; half and bf16 round the float result once, as the device does.
template<typename T>
T hostReduce(int op, bool isMax, T x, T y)
{
  if constexpr (std::is_integral<T>::value) {
    using U = typename std::make_unsigned<T>::type;
    if (op == kOpProd) return static_cast<T>(static_cast<U>(static_cast<U>(x) * static_cast<U>(y)));
    if (op == kOpMinMax) return isMax ? std::max(x, y) : std::min(x, y);
    return static_cast<T>(static_cast<U>(static_cast<U>(x) + static_cast<U>(y)));
  } else if constexpr (std::is_floating_point<T>::value) {
    if (op == kOpProd) return x * y;
    if (op == kOpMinMax) return isMax ? std::fmax(x, y) : std::fmin(x, y);
    return x + y;
  } else {
    float const r = hostReduce<float>(op, isMax, static_cast<float>(toDouble(x)), static_cast<float>(toDouble(y)));
    return fromDouble<T>(r);
  }
}

// NaN matches any NaN; min/max may return either signed zero; everything else must match bit for bit.
template<typename T>
bool laneMatches(int op, T want, T got)
{
  if constexpr (std::is_integral<T>::value) {
    return want == got;
  } else {
    double const w = toDouble(want), g = toDouble(got);
    if (std::isnan(w)) return std::isnan(g);
    if (op == kOpMinMax && w == 0) return g == 0;
    return std::memcmp(&want, &got, sizeof(T)) == 0;
  }
}

uint64_t nextRandom(uint64_t& state)
{
  state = state * 6364136223846793005ull + 1442695040888963407ull;
  return state >> 17;
}

template<typename T>
std::vector<T> edgeValues()
{
  if constexpr (std::is_integral<T>::value) {
    constexpr T lo = std::numeric_limits<T>::min(), hi = std::numeric_limits<T>::max();
    // Squares to 2^bits, so products wrap to zero.
    constexpr T root = static_cast<T>(T(1) << (4 * sizeof(T)));
    if constexpr (std::is_signed<T>::value) return {0, 1, -1, hi, lo, static_cast<T>(hi - 1), static_cast<T>(lo + 1), root};
    return {0, 1, 2, hi, static_cast<T>(hi - 1), static_cast<T>(hi / 2 + 1), static_cast<T>(hi / 2), root};
  } else {
    double const inf = std::numeric_limits<double>::infinity();
    double const nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<T> v;
    for (double x : {0.0, -0.0, 1.0, -1.5, inf, -inf, nan, maxFinite<T>(), -maxFinite<T>(), 0.5, 3.25, -1024.0})
      v.push_back(fromDouble<T>(x));
    return v;
  }
}

template<typename T>
T randomValue(uint64_t& state)
{
  if constexpr (std::is_integral<T>::value) {
    uint64_t const hi = nextRandom(state);
    return static_cast<T>((hi << 32) ^ nextRandom(state));
  } else {
    return fromDouble<T>(static_cast<double>(static_cast<int64_t>(nextRandom(state) % 2001) - 1000) * 0.125);
  }
}

// Operand 0 and 1 together cover every ordered pair of edge values, then pseudo-random values.
template<int Ty>
std::vector<uint8_t> makeLanes(int operand)
{
  using T = EltT<Ty>;
  std::vector<uint8_t> bytes(kLanes * sizeof(T));
  uint64_t state = 0x9e3779b97f4a7c15ull * (Ty + 1) + operand;
  if constexpr (kIsFp8<Ty>) {
    // Zeros (or FNUZ NaN), subnormals, NaN/max, inf (e5m2), +-1.0 and nearby normals, raw so both encodings apply.
    std::vector<uint8_t> const edges = {0x00, 0x80, 0x01, 0x81, 0x7f, 0xff, 0x7e, 0xfe,
                                        0x38, 0xb8, 0x3c, 0x40, 0x7b, 0x7c};
    size_t const k = edges.size();
    for (size_t i = 0; i < bytes.size(); i++) {
      bytes[i] = i < k * k ? edges[operand ? i % k : i / k] : static_cast<uint8_t>(nextRandom(state));
    }
  } else {
    std::vector<T> const edges = edgeValues<T>();
    size_t const k = edges.size();
    for (size_t i = 0; i < (size_t)kLanes; i++) {
      T const v = i < k * k ? edges[operand ? i % k : i / k] : randomValue<T>(state);
      std::memcpy(bytes.data() + i * sizeof(T), &v, sizeof(T));
    }
  }
  return bytes;
}

std::string hexLane(std::vector<uint8_t> const& bytes, size_t lane, size_t size)
{
  std::ostringstream os;
  os << "0x" << std::hex;
  for (size_t i = size; i-- > 0;) os << (bytes[lane * size + i] >> 4) << (bytes[lane * size + i] & 0xf);
  return os.str();
}

// ---- Fixture ---------------------------------------------------------------------------------------------------

struct GenkPolicy {};
struct GenkLlProcessor {};
struct RcclSimpleProcessor {};

class FlowReducePolicyTest : public DeviceTestBase
{
protected:
  static constexpr size_t kStateOffset = (size_t)kFifoSlots * kTreeMaxPeers * kStepSize;

  DeviceBuffer<char> backing{kStateOffset + kTreeMaxPeers * sizeof(ncclFlowConnState)};
  DeviceBuffer<int> peerDelta4G{1};
  DeviceBuffer<ncclWindow_vidmem> win{1};
  DeviceBuffer<uint32_t> abortFlag{1};
  ncclDevComm comm{};
  int blockThreads = 0;

  void SetUp() override
  {
    DeviceTestBase::SetUp();
    peerDelta4G.zero();
    // A wait that never completes gives up on the abort flag, so a broken path fails instead of hanging.
    abortFlag.upload(1);
    ncclWindow_vidmem hostWin{};
    hostWin.lsaFlatBase    = backing.ptr;
    hostWin.lsaPeerDelta4G = peerDelta4G.ptr;
    win.copyFrom(&hostWin, 1);
    comm.abortFlag      = abortFlag.ptr;
    comm.resourceWindow = win.ptr;
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    blockThreads = prop.warpSize * (kWorkerWarps + NCCL_FLOW_SIGNAL_WARPS_PER_PART);
  }

  // Positional, as the field names differ across the Flow API revisions this file must build against.
  template<unsigned Mask>
  ncclFlowConfig<Mask> flowConfig(int maxPeers) const
  {
    return {ncclSymPtr<char>(win.ptr, 0), ncclSymPtr<ncclFlowConnState>(win.ptr, kStateOffset),
            (size_t)kFifoSlots * maxPeers * kStepSize, kFifoSlots, maxPeers};
  }

  template<int Ty, int Op>
  std::vector<uint8_t> expected(uint64_t opArg, bool isMax, std::vector<uint8_t> const& a,
                                std::vector<uint8_t> const& b, int n)
  {
    using T = EltT<Ty>;
    std::vector<uint8_t> want(n * sizeof(T));
    if constexpr (kIsFp8<Ty>) {
      DeviceBuffer<uint8_t> dA(want.size()), dB(want.size()), dOut(want.size());
      dA.copyFrom(a.data(), want.size());
      dB.copyFrom(b.data(), want.size());
      kScalarReduce<Ty, Op><<<1, 256>>>(dA.ptr, dB.ptr, dOut.ptr, n, opArg);
      syncAndCheck();
      want = dOut.copyTo();
    } else {
      int const op = (Op == kOpPreMulSum || Op == kOpSumPostDiv) ? kOpSum : Op;
      for (int i = 0; i < n; i++) {
        T x, y;
        std::memcpy(&x, a.data() + i * sizeof(T), sizeof(T));
        std::memcpy(&y, b.data() + i * sizeof(T), sizeof(T));
        T const r = hostReduce<T>(op, isMax, x, y);
        std::memcpy(want.data() + i * sizeof(T), &r, sizeof(T));
      }
    }
    return want;
  }

  template<int Ty, int Op>
  void expectLanes(std::vector<uint8_t> const& want, std::vector<uint8_t> const& got, int n, std::string const& tag)
  {
    using T = EltT<Ty>;
    int const op = (Op == kOpPreMulSum || Op == kOpSumPostDiv) ? kOpSum : Op;
    ASSERT_GE(got.size(), n * sizeof(T)) << tag;
    int bad = 0;
    for (int i = 0; i < n; i++) {
      bool ok;
      if constexpr (kIsFp8<Ty>) {
        ok = want[i] == got[i];
      } else {
        T w, g;
        std::memcpy(&w, want.data() + i * sizeof(T), sizeof(T));
        std::memcpy(&g, got.data() + i * sizeof(T), sizeof(T));
        ok = laneMatches<T>(op, w, g);
      }
      if (!ok && bad++ < 8) {
        ADD_FAILURE() << tag << ": lane " << i << " want " << hexLane(want, i, sizeof(T)) << " got "
                      << hexLane(got, i, sizeof(T));
      }
    }
    EXPECT_EQ(bad, 0) << tag << ": mismatched lanes";
  }

  template<unsigned Mask, int SlicesPerChunk, int MaxPeers, ncclFlowProtocol Protocol, int Ty, int Op, typename Ops>
  std::vector<uint8_t> runSelfLoop(Ops const& ops, std::vector<uint8_t> const& a, std::vector<uint8_t> const* b,
                                   int nElts, uint64_t opArg)
  {
    size_t const bytes = nElts * sizeof(EltT<Ty>);
    backing.zero();
    DeviceBuffer<uint8_t> dA(bytes), dB(bytes), dOut(bytes);
    dA.copyFrom(a.data(), bytes);
    if (b != nullptr) dB.copyFrom(b->data(), bytes);
    dOut.zero();
    kSelfLoopProcessor<Mask, SlicesPerChunk, MaxPeers, Protocol, Ty, Op, Ops><<<1, blockThreads>>>(
      comm, flowConfig<Mask>(MaxPeers), ops, dA.ptr, b != nullptr ? dB.ptr : nullptr, dOut.ptr, nElts, opArg);
    syncAndCheck();
    return dOut.copyTo();
  }

  template<unsigned Mask, int SlicesPerChunk, int MaxPeers, ncclFlowProtocol Protocol, int Ty, int Op, typename Ops>
  void checkSelfLoop(Ops const& ops, uint64_t opArg, bool isMax, std::string const& tag)
  {
    auto const a = makeLanes<Ty>(0), b = makeLanes<Ty>(1);
    auto const got = runSelfLoop<Mask, SlicesPerChunk, MaxPeers, Protocol, Ty, Op>(ops, a, &b, kProcessElts, opArg);
    if (HasFatalFailure()) return;
    expectLanes<Ty, Op>(expected<Ty, Op>(opArg, isMax, a, b, kProcessElts), got, kProcessElts, tag);
  }

  template<int Ty, int Op>
  void check(GenkPolicy, uint64_t opArg, bool isMax, std::string const& tag)
  {
    auto const a = makeLanes<Ty>(0), b = makeLanes<Ty>(1);
    size_t const nPacks = a.size() / sizeof(uint64_t);
    DeviceBuffer<uint64_t> dA(nPacks), dB(nPacks), dOut(nPacks);
    dA.copyFrom(reinterpret_cast<uint64_t const*>(a.data()), nPacks);
    dB.copyFrom(reinterpret_cast<uint64_t const*>(b.data()), nPacks);
    kGenkReducePacked<Ty, Op><<<1, 256>>>(dA.ptr, dB.ptr, dOut.ptr, (int)nPacks, opArg);
    syncAndCheck();
    std::vector<uint64_t> const packs = dOut.copyTo();
    std::vector<uint8_t> got(a.size());
    std::memcpy(got.data(), packs.data(), got.size());
    expectLanes<Ty, Op>(expected<Ty, Op>(opArg, isMax, a, b, kLanes), got, kLanes, tag);
  }

  // The Genk Ring consumers' LL processor: GIN-capable backend mask, one slice per chunk, one peer.
  template<int Ty, int Op>
  void check(GenkLlProcessor, uint64_t opArg, bool isMax, std::string const& tag)
  {
    checkSelfLoop<kGenkMask, 1, kRingMaxPeers, ncclFlowProtocolLL, Ty, Op>(ncclGenkFlowOps{}, opArg,
                                                                                         isMax, tag);
  }

  // The Genk Ring consumers' Simple processor shape, with the RCCL-ordered adapter in place of ncclGenkFlowOps.
  template<int Ty, int Op>
  void check(RcclSimpleProcessor, uint64_t opArg, bool isMax, std::string const& tag)
  {
    checkSelfLoop<kGenkMask, kRingSimpleSlicesPerChunk, kRingMaxPeers, ncclFlowProtocolSimple, Ty, Op>(
      RcclOrderedFlowOps{}, opArg, isMax, tag);
  }

  template<typename Check, int Ty>
  void sweepOps()
  {
    std::string const type = kTypeNames[Ty];
    check<Ty, kOpSum>(Check{}, 0, false, type + " sum");
    check<Ty, kOpProd>(Check{}, 0, false, type + " prod");
    check<Ty, kOpMinMax>(Check{}, minMaxArg<Ty>(false), false, type + " min");
    check<Ty, kOpMinMax>(Check{}, minMaxArg<Ty>(true), true, type + " max");
  }

  // Every (reduction, type) pair the Genk generator emits for Reduce, AllReduce and ReduceScatter (generate.py).
  template<typename Check>
  void sweepGenkMatrix()
  {
    sweepOps<Check, kI8>();
    sweepOps<Check, kU8>();
    sweepOps<Check, kI32>();
    sweepOps<Check, kU32>();
    sweepOps<Check, kI64>();
    sweepOps<Check, kU64>();
    sweepOps<Check, kF16>();
    sweepOps<Check, kF32>();
    sweepOps<Check, kF64>();
    sweepOps<Check, kBf16>();
    sweepOps<Check, kF8e4m3>();
    sweepOps<Check, kF8e5m2>();
  }

  template<int Ty>
  void checkRedOpArg(bool isMax)
  {
    using T = EltT<Ty>;
    std::string const tag = std::string(kTypeNames[Ty]) + (isMax ? " max" : " min");
    constexpr int perPack = sizeof(uint64_t) / sizeof(T);
    // Lanes where min and max differ, so the opposite operator would pick the other operand.
    std::vector<uint64_t> packs(2, 0);
    for (int j = 0; j < perPack; j++) {
      uint8_t* const lo = reinterpret_cast<uint8_t*>(&packs[0]) + j * sizeof(T);
      uint8_t* const hi = reinterpret_cast<uint8_t*>(&packs[1]) + j * sizeof(T);
      if constexpr (kIsFp8<Ty>) {
        *lo = static_cast<uint8_t>(0x11 + 2 * j);
        *hi = static_cast<uint8_t>(0x10 + 2 * (perPack - j));
      } else {
        T const x = fromDouble<T>(2 * j + 1), y = fromDouble<T>(2 * (perPack - j));
        std::memcpy(lo, &x, sizeof(T));
        std::memcpy(hi, &y, sizeof(T));
      }
    }
    DeviceBuffer<uint64_t> dPacks(2), dOut(7);
    dPacks.copyFrom(packs);
    kGenkRedOpArg<Ty><<<1, 1>>>(minMaxArg<Ty>(isMax), minMaxArg<Ty>(!isMax), dPacks.ptr, dOut.ptr);
    syncAndCheck();
    std::vector<uint64_t> const out = dOut.copyTo();
    EXPECT_EQ(out[0], minMaxArg<Ty>(isMax)) << tag << ": MinMax must forward its xormask";
    EXPECT_EQ(out[1], 0u) << tag << ": Sum has no argument";
    EXPECT_EQ(out[2], 0u) << tag << ": Prod has no argument";
    EXPECT_EQ(out[3], 0u) << tag << ": Copy has no argument";
    EXPECT_EQ(out[4], out[5]) << tag << ": the operator rebuilt from the forwarded argument reduces differently";
    EXPECT_NE(out[5], out[6]) << tag << ": min and max agree on these packs, so the check above is vacuous";
  }
};

// ncclGenkFlowOps::reducePacked, the operation Genk's LL and LL128 processors call, for every Genk reduction and type
// against a host reference (fp8 against the scalar device reduce): integer wraparound, signed and unsigned min/max,
// float NaN/inf/signed zero.
TEST_F(FlowReducePolicyTest, GenkPolicyReducePackedMatchesReference)
{
  sweepGenkMatrix<GenkPolicy>();
}

// "Genk supports basic reductions but applies no pre-op or post-op": average and pre-scaled sums reduce as plain sums.
TEST_F(FlowReducePolicyTest, GenkPolicyReducePackedAppliesNoPreOrPostOp)
{
  check<kU8, kOpSumPostDiv>(GenkPolicy{}, uint64_t(4) << 1, false, "u8 sumpostdiv");
  check<kU32, kOpSumPostDiv>(GenkPolicy{}, uint64_t(4) << 1, false, "u32 sumpostdiv");
  check<kU64, kOpSumPostDiv>(GenkPolicy{}, uint64_t(4) << 1, false, "u64 sumpostdiv");
  check<kF32, kOpSumPostDiv>(GenkPolicy{}, scalarArg(0.25f), false, "f32 sumpostdiv");
  check<kF16, kOpPreMulSum>(GenkPolicy{}, scalarArg(__float2half(0.5f)), false, "f16 premulsum");
  check<kF32, kOpPreMulSum>(GenkPolicy{}, scalarArg(0.5f), false, "f32 premulsum");
  check<kF64, kOpPreMulSum>(GenkPolicy{}, scalarArg(0.25), false, "f64 premulsum");
}

// ncclGenkRedOpArg is the only operator state Genk's Simple path forwards to reduceCopy: MinMax's xormask, which also
// selects min or max for floats, and nothing for the other operators.
TEST_F(FlowReducePolicyTest, GenkRedOpArgForwardsOnlyMinMaxMask)
{
  for (bool isMax : {false, true}) {
    checkRedOpArg<kI8>(isMax);
    checkRedOpArg<kU8>(isMax);
    checkRedOpArg<kI32>(isMax);
    checkRedOpArg<kU32>(isMax);
    checkRedOpArg<kI64>(isMax);
    checkRedOpArg<kU64>(isMax);
    checkRedOpArg<kF16>(isMax);
    checkRedOpArg<kF32>(isMax);
    checkRedOpArg<kF64>(isMax);
    checkRedOpArg<kBf16>(isMax);
    checkRedOpArg<kF8e4m3>(isMax);
    checkRedOpArg<kF8e5m2>(isMax);
  }
}

// The LL processor type of Genk's Ring AllReduce, ReduceScatter and Reduce, constructed with ncclGenkFlowOps as
// they do, reduces the received FIFO with the local operand for every Genk reduction and type.
TEST_F(FlowReducePolicyTest, GenkLlRingProcessorReducesThroughPolicy)
{
  sweepGenkMatrix<GenkLlProcessor>();
}

// Tree AllReduce's LL processor (three connections per part) and the LSA-only processor the Windows build of the
// Genk consumers uses.
TEST_F(FlowReducePolicyTest, GenkLlTreeAndLsaProcessorsReduceThroughPolicy)
{
  checkSelfLoop<kGenkMask, 1, kTreeMaxPeers, ncclFlowProtocolLL, kF32, kOpSum>(ncclGenkFlowOps{}, 0, false,
                                                                                            "tree f32 sum");
  checkSelfLoop<kGenkMask, 1, kTreeMaxPeers, ncclFlowProtocolLL, kI64, kOpMinMax>(
    ncclGenkFlowOps{}, minMaxArg<kI64>(true), true, "tree i64 max");
  checkSelfLoop<kGenkMask, 1, kTreeMaxPeers, ncclFlowProtocolLL, kBf16, kOpProd>(ncclGenkFlowOps{}, 0,
                                                                                              false, "tree bf16 prod");
  checkSelfLoop<0, 1, kRingMaxPeers, ncclFlowProtocolLL, kF16, kOpSum>(ncclGenkFlowOps{}, 0, false, "lsa f16 sum");
  checkSelfLoop<0, 1, kRingMaxPeers, ncclFlowProtocolLL, kU8, kOpMinMax>(ncclGenkFlowOps{}, minMaxArg<kU8>(false),
                                                                         false, "lsa u8 min");
  checkSelfLoop<0, 1, kRingMaxPeers, ncclFlowProtocolLL, kF8e5m2, kOpMinMax>(
    ncclGenkFlowOps{}, minMaxArg<kF8e5m2>(true), true, "lsa f8e5m2 max");
}

// AllGather and Broadcast pass FuncCopy<uint8_t>; a receive with no local operand forwards the FIFO unchanged.
TEST_F(FlowReducePolicyTest, GenkLlProcessorCopiesForAllGatherAndBroadcast)
{
  auto const a = makeLanes<kU8>(0);
  auto const got = runSelfLoop<kGenkMask, 1, kRingMaxPeers, ncclFlowProtocolLL, kU8, kOpCopy>(
    ncclGenkFlowOps{}, a, nullptr, kProcessElts, 0);
  if (HasFatalFailure()) return;
  expectLanes<kU8, kOpCopy>(a, got, kProcessElts, "u8 copy");
}

// The Simple processor shape of Genk's Ring consumers reduces through a caller policy over RCCL's reduceCopy for every
// Genk reduction and type. ncclGenkFlowOps itself cannot stand in here; see RcclOrderedFlowOps.
TEST_F(FlowReducePolicyTest, SimpleRingProcessorReducesThroughRcclOrderedPolicy)
{
  sweepGenkMatrix<RcclSimpleProcessor>();
}

// The Simple processor calls the caller's object (copied, never default-constructed) with the documented template
// arguments, MaxSrcs = 1 + (Recv ? MaxPeers : 0) and MaxDsts = 1 + (Send ? MaxPeers : 0), and the caller's operator.
TEST_F(FlowReducePolicyTest, SimpleProcessorCallsCallerPolicy)
{
  constexpr int kTag = 0x5eed;
  DeviceBuffer<int> log(1 + kMaxRecordedCalls * kRecordInts);
  auto const run = [&](auto ty, auto op, uint64_t opArg, bool isMax, char const* tag) {
    constexpr int Ty = decltype(ty)::value;
    constexpr int Op = decltype(op)::value;
    log.zero();
    checkSelfLoop<0, 1, kRingMaxPeers, ncclFlowProtocolSimple, Ty, Op>(RecordingFlowOps(log.ptr, kTag), opArg, isMax,
                                                                       tag);
    std::vector<int> const rec = log.copyTo();
    ASSERT_EQ(rec[0], 2) << tag << ": one reduceCopy call per process()";
    std::vector<int> const send(rec.begin() + 1, rec.begin() + 1 + kRecordInts);
    std::vector<int> const recv(rec.begin() + 1 + kRecordInts, rec.begin() + 1 + 2 * kRecordInts);
    EXPECT_EQ(send, (std::vector<int>{1, 2, 1, 1, kProcessElts, kTag})) << tag << ": send-only call";
    EXPECT_EQ(recv, (std::vector<int>{2, 1, 2, 1, kProcessElts, kTag})) << tag << ": receive-reduce call";
  };
  run(std::integral_constant<int, kF32>{}, std::integral_constant<int, kOpSum>{}, 0, false, "f32 sum");
  run(std::integral_constant<int, kI32>{}, std::integral_constant<int, kOpMinMax>{}, minMaxArg<kI32>(true), true,
      "i32 max");
}

// The LL processor combines each received line with the local one through the caller's reducePacked, not a built-in
// reduction: under FuncSum the result is the policy's XOR.
TEST_F(FlowReducePolicyTest, LlProcessorCallsCallerPackedReduction)
{
  constexpr uint64_t kSalt = 0x0123456789abcdefull;
  auto const a = makeLanes<kU32>(0), b = makeLanes<kU32>(1);
  auto const got =
    runSelfLoop<0, 1, kRingMaxPeers, ncclFlowProtocolLL, kU32, kOpSum>(XorFlowOps{kSalt}, a, &b, kProcessElts, 0);
  if (HasFatalFailure()) return;
  std::vector<uint8_t> want(kProcessElts * sizeof(uint32_t));
  for (int i = 0; i < kProcessElts; i++) {
    uint32_t x, y;
    std::memcpy(&x, a.data() + i * sizeof(x), sizeof(x));
    std::memcpy(&y, b.data() + i * sizeof(y), sizeof(y));
    uint32_t const r = x ^ y ^ static_cast<uint32_t>(kSalt >> (32 * (i % 2)));
    std::memcpy(want.data() + i * sizeof(r), &r, sizeof(r));
  }
  expectLanes<kU32, kOpSum>(want, got, kProcessElts, "u32 xor policy");
}

} // namespace
} // namespace RcclUnitTesting
