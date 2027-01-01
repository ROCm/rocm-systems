/*************************************************************************
 * Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.
 *
 * IR_test.cpp — Comprehensive functional test for librccl_device.bc
 *
 * GoogleTest port of the original standalone driver. Tests every active API
 * exported by nccl_device_wrapper__impl.h, with one GTest case per API group
 * so the suite can be filtered with --gtest_filter and consumed by the RCCL
 * test_runner / CI exactly like the other rccl-UnitTests* binaries:
 *
 *   [A]  ncclGetPeerPointerTeam
 *   [A2] ncclLsaBarrierSession_C_size/_C_alignof and their GIN/composite
 *          peers match the session struct sizes and alignments
 *   [A3] ncclGetResourceBufferPeerPointer_X — the flattened team reaches the
 *          peer-pointer math in {nRanks, rank, stride} order
 *   [B1] ncclCoopAnyInitThread   + ncclCoopSize/ThreadRank/NumThreads
 *   [B2] ncclCoopAnyInitWarp     + ncclCoopSize/ThreadRank/NumThreads
 *   [B3] ncclCoopAnyInitLanes    + ncclCoopSize/ThreadRank/NumThreads
 *          tested with full mask (0xFFFF…), sparse mask, single-bit mask
 *          and __activemask() / ncclCoopCoalesced() on a partially active wave
 *   [B4] ncclCoopAnyInitWarpSpan + ncclCoopSize/ThreadRank/NumThreads
 *          tested with 1-warp and 2-warp spans
 *   [B5] ncclCoopAnyInitCta      + ncclCoopSize/ThreadRank/NumThreads
 *          tested with block-size 64 and 128
 *   [B6] ncclCoopSync — all five coop types; kernel-completion check
 *   [B7] ncclLsaBarrierSession{Init,Arrive,Wait,Sync,Destroy}
 *          — sizeof / alignment structural check: PASS
 *          — Init/Sync/Destroy on a one-rank stand-in ncclDevComm: Destroy
 *            persists the epoch the next session starts from, and with a
 *            warp or CTA coop every thread sees it when Destroy returns
 *          — ncclLsaBarrierSessionInitH_P keeps a four-rank team's
 *            {nRanks, rank, stride} order and reads the epoch through the
 *            handle pointer
 *          — other runtime invocations: SKIP (require a live ncclDevComm)
 *   [C0] bucket-C export/link coverage — takes the device address of all seven
 *          ncclGin/composite barrier thunks and checks each resolves from the
 *          bitcode (covers the functions without needing live resources)
 *   [C1] ncclGinBarrierSession{Init,Sync}
 *          — sizeof / alignment structural check: PASS
 *          — runtime invocations: SKIP (require a live ncclDevComm + GIN net)
 *          — ncclGinBarrierSessionInit_P keeps the team's {nRanks, rank,
 *            stride} and the handle's {signal0, unused} order, on a stand-in
 *            ncclDevComm with one GIN proxy connection
 *   [C2] ncclBarrierSession{Init,Sync}  (composite inner-LSA + outer-GIN)
 *          — sizeof / alignment structural check: PASS
 *          — runtime invocations: SKIP (require a live ncclDevComm + GIN net)
 *          — ncclBarrierSessionInit_P keeps the inner and outer teams' order
 *            and builds no dense GIN barrier, on the same stand-in
 *
 * Build is NOT a normal CMake/GTest build: librccl_device.bc must already
 * exist (cmake -DNCCL_EMIT_LLVM_IR=ON) and the translation unit must be compiled
 * by hipcc at -O0 with the bitcode routed to the AMDGPU device-side LTO link.
 * The pytest harness in test/ir-device/ drives the build + run in CI (it links
 * GTest and emits the bitcode on demand); see test/ir-device/tests/conftest.py.
 ************************************************************************/

#include <hip/hip_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

#include <nccl.h>
#include <nccl_device_wrapper.h>

/* -----------------------------------------------------------------------
 * Compile-time structural checks — these fire during compilation, not at
 * runtime, so any failure here means the build itself breaks.
 * ---------------------------------------------------------------------- */
static_assert(sizeof(ncclLsaBarrierSession_C) > 0,
              "ncclLsaBarrierSession_C must have non-zero size");
static_assert(alignof(ncclLsaBarrierSession_C) >= 1,
              "ncclLsaBarrierSession_C must have valid alignment");

/* [C] GIN + composite barrier session structs — enabling bucket [C] makes
 * these compile; the static_asserts guard against a regression that would
 * silently strip the wrapper structs back out of the build. */
static_assert(sizeof(ncclGinBarrierSession_C) > 0,
              "ncclGinBarrierSession_C must have non-zero size");
static_assert(alignof(ncclGinBarrierSession_C) >= 1,
              "ncclGinBarrierSession_C must have valid alignment");
static_assert(sizeof(ncclBarrierSession_C) > 0,
              "ncclBarrierSession_C must have non-zero size");
static_assert(alignof(ncclBarrierSession_C) >= 1,
              "ncclBarrierSession_C must have valid alignment");

/* [C] ABI pin: the barrier-session Init thunks take the ncclGin_C by pointer.
 * NCCL 2.31.2 (NVIDIA/nccl#2243, issue #2242) switched them from by-value
 * because frontends that emit their own IR (CuTeDSL) spilled the by-value
 * struct to an under-aligned stack slot, and the C++ side's 8-byte load of
 * the leading `ncclDevComm const&` faulted. A C++ caller always aligns the
 * argument correctly, so no runtime test here can reproduce that fault;
 * pinning the exported signature is what catches a regression to by-value.
 * decltype() is unevaluated, so naming these __device__ thunks from host
 * scope is fine. */
static_assert(
    std::is_same<decltype(&ncclGinBarrierSessionInit),
                 void (*)(ncclGinBarrierSession_C*, ncclCoopAny,
                          ncclGin_C const*, ncclTeam, ncclGinBarrierHandle,
                          uint32_t)>::value,
    "ncclGinBarrierSessionInit must take ncclGin_C by pointer (IR ABI)");
static_assert(
    std::is_same<decltype(&ncclBarrierSessionInit),
                 void (*)(ncclBarrierSession_C*, ncclCoopAny, ncclTeam,
                          ncclTeam, ncclGin_C const*, ncclLsaBarrierHandle,
                          ncclGinBarrierHandle, uint32_t, bool,
                          ncclMultimemHandle)>::value,
    "ncclBarrierSessionInit must take ncclGin_C by pointer (IR ABI)");

/* -----------------------------------------------------------------------
 * Error checking — fail the current GTest assertion rather than exit(),
 * so a HIP error in one case does not abort the whole binary.
 * ---------------------------------------------------------------------- */
#define HIP_ASSERT(stmt)                                                     \
  do {                                                                       \
    hipError_t _e = (stmt);                                                  \
    ASSERT_EQ(_e, hipSuccess)                                                \
        << "HIP error " << (int)_e << " (" << hipGetErrorName(_e) << ") at " \
        << __FILE__ << ":" << __LINE__ << ": " << hipGetErrorString(_e);     \
  } while (0)

/* -----------------------------------------------------------------------
 * Shared device-side output struct
 * ---------------------------------------------------------------------- */
struct CoopResult { int size, rank, num_threads; };

/* =====================================================================
 * Test fixture — selects a device once and caches its warp size.
 * ==================================================================== */
class IRDeviceTest : public ::testing::Test {
 protected:
  static int warpSize_;

  static void SetUpTestSuite() {
    int nDev = 0;
    ASSERT_EQ(hipGetDeviceCount(&nDev), hipSuccess);
    ASSERT_GT(nDev, 0) << "No HIP devices found";
    ASSERT_EQ(hipSetDevice(0), hipSuccess);
    hipDeviceProp_t prop{};
    ASSERT_EQ(hipGetDeviceProperties(&prop, 0), hipSuccess);
    warpSize_ = prop.warpSize;
    std::printf("[IR_test] device 0: %s  warpSize=%d\n", prop.name, warpSize_);
  }
};
int IRDeviceTest::warpSize_ = 0;

/* =====================================================================
 * [A] Bucket A — ncclGetPeerPointerTeam
 * ==================================================================== */

struct PeerCase {
  int      lsaRank, worldRank;
  uint32_t stride4G;
  size_t   offset;
  int      tm_nRanks, tm_rank, tm_stride, peer;
};

/* The window's lsaPeerDelta4G entry for the case's peer, as the host fills it for a contiguous LSA team. */
static int32_t peer_delta4G(const PeerCase& c) {
  int i = c.lsaRank + (c.peer - c.tm_rank) * c.tm_stride;
  return (int32_t)(uint32_t)((int32_t)i * (int32_t)c.stride4G);
}

/* World rank of the case's peer: the index ncclGetPeerPointer reads lsaPeerDelta4G at. */
static int peer_world_rank(const PeerCase& c) {
  return c.worldRank + (c.peer - c.tm_rank) * c.tm_stride;
}

/* Reference pointer-arithmetic for core__funcs.h: base advanced by the peer's delta (in 4 GiB units), plus offset. */
static uintptr_t host_peer_ptr(uintptr_t base, const PeerCase& c) {
  uint32_t delta4G = (uint32_t)peer_delta4G(c);
  uint32_t lo      = (uint32_t)(base & 0xFFFFFFFFu);
  uint32_t hi      = (uint32_t)(base >> 32) + delta4G;
  uintptr_t shift  = ((uintptr_t)hi << 32) | lo;
  return shift + c.offset;
}

static const PeerCase kPeerCases[] = {
  /* worldRank = tm_rank * tm_stride: the caller's own world rank, so every peer's world rank is >= 0. */
  /* lsaRank  worldRank  stride4G  offset             tm_nRanks  tm_rank  tm_stride  peer */
  {  0,       0,         0,        0,                  1,         0,       1,         0   },
  {  0,       0,         1,        64,                 2,         0,       1,         1   },
  {  0,       1,         1,        64,                 2,         1,       1,         0   },
  {  0,       0,         2,        128,                4,         0,       1,         3   },
  {  0,       0,         1,        0,                  8,         0,       2,         4   },
  {  5,       0,         1,        0,                  1,         0,       1,         0   },
  {  0,       0,         1,        0xDEADBEEFull,      1,         0,       1,         0   },
  {  0,       0,         0x10,     0,                  2,         0,       1,         1   },
  {  3,       1,         2,        512,                4,         1,       1,         2   },
  {  0,       0,         7,        0,                  1,         0,       1,         0   },
  {  0,       0,         1,        0xCAFEBABEull,      2,         0,       1,         1   },
  {  2,       1,         1,        0,                  3,         1,       1,         2   },
  {  0,       1,         4,        0x1000,             2,         1,       1,         0   },
  {  1,       2,         1,        8,                  4,         2,       1,         3   },
  {  0,       0,         15,       0x40000000ull,      1,         0,       1,         0   },
  {  4,       6,         3,        16,                 8,         3,       2,         6   },
  /* Additional edge cases */
  {  0,       0,         0,        0xFFFFFFFFull,      1,         0,       1,         0   },  /* max offset */
  {  0,       0,         0xFFFF,   0,                  2,         0,       1,         1   },  /* large stride */
  { -1,       0,         1,        0,                  1,         0,       1,         0   },  /* negative lsaRank */
  {  0,       3,         1,        0,                  4,         3,       1,         0   },  /* wrap-around peer */
};

/* Per-case lsaPeerDelta4G table width; every case's peer world rank is below it. */
constexpr int kDeltaTableSize = 64;

__global__ void k_peer_ptr(char* base, const PeerCase* cases, const int* deltas, int N, void** out) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= N) return;
  const PeerCase c = cases[t];
  ncclWindow_vidmem w{};
  w.winHost        = nullptr;
  w.lsaFlatBase    = base;
  w.lsaRank        = c.lsaRank;
  w.worldRank      = c.worldRank;
  w.stride4G       = c.stride4G;
  w.lsaPeerDelta4G = deltas + t * kDeltaTableSize;
  w.mcOffset4K     = 0;
  ncclTeam tm{ c.tm_nRanks, c.tm_rank, c.tm_stride };
  out[t] = ncclGetPeerPointerTeam(&w, c.offset, tm, c.peer);
}

TEST_F(IRDeviceTest, A_GetPeerPointerTeam) {
  constexpr int N = (int)(sizeof kPeerCases / sizeof kPeerCases[0]);
  const uintptr_t base = 0x100000000ull;

  std::vector<int> deltas((size_t)N * kDeltaTableSize, NCCL_LSA_PEER_DELTA4G_INVALID);
  for (int i = 0; i < N; ++i) {
    int world = peer_world_rank(kPeerCases[i]);
    ASSERT_TRUE(world >= 0 && world < kDeltaTableSize) << "peer case " << i;
    deltas[(size_t)i * kDeltaTableSize + world] = peer_delta4G(kPeerCases[i]);
  }

  PeerCase* d_cases = nullptr; int* d_deltas = nullptr; void** d_out = nullptr;
  HIP_ASSERT(hipMalloc(&d_cases,  sizeof kPeerCases));
  HIP_ASSERT(hipMalloc(&d_deltas, sizeof(int) * deltas.size()));
  HIP_ASSERT(hipMalloc(&d_out,    sizeof(void*) * N));
  HIP_ASSERT(hipMemcpy(d_cases, kPeerCases, sizeof kPeerCases,
                       hipMemcpyHostToDevice));
  HIP_ASSERT(hipMemcpy(d_deltas, deltas.data(), sizeof(int) * deltas.size(),
                       hipMemcpyHostToDevice));

  k_peer_ptr<<<1, N>>>((char*)base, d_cases, d_deltas, N, d_out);
  HIP_ASSERT(hipGetLastError());
  HIP_ASSERT(hipDeviceSynchronize());

  std::vector<void*> got(N);
  HIP_ASSERT(hipMemcpy(got.data(), d_out, sizeof(void*) * N,
                       hipMemcpyDeviceToHost));
  HIP_ASSERT(hipFree(d_cases));
  HIP_ASSERT(hipFree(d_deltas));
  HIP_ASSERT(hipFree(d_out));

  for (int i = 0; i < N; ++i) {
    SCOPED_TRACE("peer case " + std::to_string(i));
    EXPECT_EQ((uintptr_t)got[i], host_peer_ptr(base, kPeerCases[i]));
  }
}

/* [A2] The session size and alignment getters, and ncclGin_C's, let a frontend that emits its own IR size and
 * align that storage without mirroring the C++ layout, so each must match the struct this header gives a C++
 * consumer. */
__global__ void k_session_sizes(size_t* out) {
  out[0] = ncclLsaBarrierSession_C_size();
  out[1] = ncclGinBarrierSession_C_size();
  out[2] = ncclBarrierSession_C_size();
  out[3] = (size_t)ncclGin_C_sizeof();
  out[4] = (size_t)ncclGin_C_alignof();
  out[5] = ncclLsaBarrierSession_C_alignof();
  out[6] = ncclGinBarrierSession_C_alignof();
  out[7] = ncclBarrierSession_C_alignof();
}

TEST_F(IRDeviceTest, A2_SessionSizeGetters) {
  constexpr int N = 8;
  size_t* d = nullptr;
  HIP_ASSERT(hipMalloc(&d, sizeof(size_t) * N));
  HIP_ASSERT(hipMemset(d, 0, sizeof(size_t) * N));
  k_session_sizes<<<1, 1>>>(d);
  HIP_ASSERT(hipGetLastError());
  HIP_ASSERT(hipDeviceSynchronize());
  size_t got[N] = {};
  HIP_ASSERT(hipMemcpy(got, d, sizeof got, hipMemcpyDeviceToHost));
  HIP_ASSERT(hipFree(d));

  EXPECT_EQ(got[0], sizeof(ncclLsaBarrierSession_C)) << "ncclLsaBarrierSession_C_size";
  EXPECT_EQ(got[1], sizeof(ncclGinBarrierSession_C)) << "ncclGinBarrierSession_C_size";
  EXPECT_EQ(got[2], sizeof(ncclBarrierSession_C)) << "ncclBarrierSession_C_size";
  EXPECT_EQ(got[3], sizeof(ncclGin_C)) << "ncclGin_C_sizeof";
  EXPECT_EQ(got[4], alignof(ncclGin_C)) << "ncclGin_C_alignof";
  EXPECT_EQ(got[5], alignof(ncclLsaBarrierSession_C)) << "ncclLsaBarrierSession_C_alignof";
  EXPECT_EQ(got[6], alignof(ncclGinBarrierSession_C)) << "ncclGinBarrierSession_C_alignof";
  EXPECT_EQ(got[7], alignof(ncclBarrierSession_C)) << "ncclBarrierSession_C_alignof";
}

/* [A3] ncclGetResourceBufferPeerPointer_X builds ncclTeam from {nRanks, rank, stride}. In each case the three
 * fields differ, and every other order of them lands on a different LSA peer, so a wrong order returns a
 * different pointer instead of reading the lsaPeerDelta4G table of the stand-in devcomm (which would fault). */
struct ResBufCase {
  int lsaRank, lsaSize;
  uint32_t stride4G;
  unsigned int handle;
  int tm_nRanks, tm_rank, tm_stride, peer;
};

static const ResBufCase kResBufCases[] = {
  /* {lsaRank, lsaSize, stride4G, handle, tm_nRanks, tm_rank, tm_stride, peer} */
  {3, 32, 1, 1, 5, 1, 3, 4}, /* LSA peer 12; the other orders give 0, 2, 4, 8 and 18 */
  {4, 8, 2, 3, 3, 1, 2, 2},  /* LSA peer 6; the other orders give 2, 3, 4, 4 and 7 */
};

constexpr uintptr_t kResBufBase = 0x100000000ull;

__global__ void k_resbuf_peer_ptr(const ResBufCase* cases, int N, void** out) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= N) return;
  const ResBufCase c = cases[t];
  ncclDevComm comm{};
  comm.rank = comm.lsaRank = c.lsaRank;
  comm.nRanks = comm.lsaSize = c.lsaSize;
  comm.resourceWindow_inlined.lsaFlatBase = reinterpret_cast<char*>(kResBufBase);
  comm.resourceWindow_inlined.stride4G = c.stride4G;
  out[t] = ncclGetResourceBufferPeerPointer_X(&comm, c.handle, c.tm_nRanks, c.tm_rank, c.tm_stride, c.peer);
}

TEST_F(IRDeviceTest, A3_ResourceBufferPeerPointerShim) {
  constexpr int N = (int)(sizeof kResBufCases / sizeof kResBufCases[0]);
  ResBufCase* d_cases = nullptr;
  void** d_out = nullptr;
  HIP_ASSERT(hipMalloc(&d_cases, sizeof kResBufCases));
  HIP_ASSERT(hipMalloc(&d_out, sizeof(void*) * N));
  HIP_ASSERT(hipMemcpy(d_cases, kResBufCases, sizeof kResBufCases, hipMemcpyHostToDevice));
  k_resbuf_peer_ptr<<<1, N>>>(d_cases, N, d_out);
  HIP_ASSERT(hipGetLastError());
  HIP_ASSERT(hipDeviceSynchronize());
  std::vector<void*> got(N);
  HIP_ASSERT(hipMemcpy(got.data(), d_out, sizeof(void*) * N, hipMemcpyDeviceToHost));
  HIP_ASSERT(hipFree(d_cases));
  HIP_ASSERT(hipFree(d_out));

  for (int i = 0; i < N; ++i) {
    const ResBufCase& c = kResBufCases[i];
    SCOPED_TRACE("resource-buffer case " + std::to_string(i));
    int lsaPeer = c.lsaRank + (c.peer - c.tm_rank) * c.tm_stride;
    ASSERT_TRUE(lsaPeer >= 0 && lsaPeer < c.lsaSize);
    uintptr_t want = kResBufBase + ((uintptr_t)(uint32_t)(lsaPeer * (int)c.stride4G) << 32) + 128u * c.handle;
    EXPECT_EQ((uintptr_t)got[i], want);
  }
}

/* =====================================================================
 * [B1–B5] Coop kernels — one per init type
 *
 * Workaround for a ROCm 7.x AMDGPU codegen bug: when threadIdx.x is used
 * directly as a scatter-store index after indirect function calls (vtable
 * dispatch), the compiler hoists the kernel-argument SGPR load to the top
 * of the function but omits the required s_waitcnt lgkmcnt(0) before the
 * global_store that uses that SGPR as a base address.  The store fires with
 * a stale (zero) SGPR, writes to NULL, triggers an XNACK page-fault retry
 * loop, and the wavefront hangs indefinitely.
 *
 * Using `tid = blockIdx.x * blockDim.x + threadIdx.x` forces the compiler
 * to compute a full 64-bit VGPR address (via v_lshl_add_u64 + s_waitcnt)
 * and selects the correct addressing mode for global_store.
 * ==================================================================== */

__global__ void k_coop_thread_r(CoopResult* out) {
  ncclCoopAny coop; ncclCoopAnyInitThread(&coop);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  out[tid] = { ncclCoopSize(&coop),
               ncclCoopThreadRank(&coop),
               ncclCoopNumThreads(&coop) };
}

__global__ void k_coop_warp_r(CoopResult* out) {
  ncclCoopAny coop; ncclCoopAnyInitWarp(&coop);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  out[tid] = { ncclCoopSize(&coop),
               ncclCoopThreadRank(&coop),
               ncclCoopNumThreads(&coop) };
}

__global__ void k_coop_lanes_r(CoopResult* out, uint64_t mask) {
  ncclCoopAny coop; ncclCoopAnyInitLanes(&coop, mask);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  out[tid] = { ncclCoopSize(&coop),
               ncclCoopThreadRank(&coop),
               ncclCoopNumThreads(&coop) };
}

__global__ void k_coop_warpspan_r(CoopResult* out, int warp0, int nWarps, int id) {
  /* Data-only kernel (size/rank accessors, no sync) -> no barrier scratch needed. */
  ncclCoopAny coop; ncclCoopAnyInitWarpSpan(&coop, warp0, nWarps, id, /*barrierLds=*/nullptr);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  out[tid] = { ncclCoopSize(&coop),
               ncclCoopThreadRank(&coop),
               ncclCoopNumThreads(&coop) };
}

__global__ void k_coop_cta_r(CoopResult* out) {
  ncclCoopAny coop; ncclCoopAnyInitCta(&coop);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  out[tid] = { ncclCoopSize(&coop),
               ncclCoopThreadRank(&coop),
               ncclCoopNumThreads(&coop) };
}

/* =====================================================================
 * [B6] Sync kernels — write 1 after sync, host checks all slots == 1
 * ==================================================================== */

__global__ void k_sync_thread  (int* out)                               { ncclCoopAny c; ncclCoopAnyInitThread  (&c);                ncclCoopSync(&c); int t=blockIdx.x*blockDim.x+threadIdx.x; out[t]=1; }
__global__ void k_sync_warp    (int* out)                               { ncclCoopAny c; ncclCoopAnyInitWarp    (&c);                ncclCoopSync(&c); int t=blockIdx.x*blockDim.x+threadIdx.x; out[t]=1; }
__global__ void k_sync_lanes   (int* out, uint64_t mask)                { ncclCoopAny c; ncclCoopAnyInitLanes   (&c, mask);          ncclCoopSync(&c); int t=blockIdx.x*blockDim.x+threadIdx.x; out[t]=1; }
__global__ void k_sync_warpspan(int* out, int warp0, int nWarps, int id){
  /* Kernel owns the named-barrier LDS and hands it to the bitcode thunk, so the
   * backend sizes it into THIS kernel's group segment (see coop.h rationale). */
  __shared__ ncclCoopNamedBarrierSlot bar[ncclCoopNamedBarrierSlots];
  ncclCoopNamedBarrierInit(bar);
  ncclCoopAny c; ncclCoopAnyInitWarpSpan(&c, warp0, nWarps, id, bar);
  ncclCoopSync(&c); int t=blockIdx.x*blockDim.x+threadIdx.x; out[t]=1;
}
__global__ void k_sync_cta     (int* out)                               { ncclCoopAny c; ncclCoopAnyInitCta     (&c);                ncclCoopSync(&c); int t=blockIdx.x*blockDim.x+threadIdx.x; out[t]=1; }

/* =====================================================================
 * Helpers: launch-check-free pattern
 * ==================================================================== */

/* Run a coop_r kernel and return the result array. */
template<typename Kern, typename... Args>
static std::vector<CoopResult>
launch_coop_r(Kern kern, int N, Args... args) {
  CoopResult* d = nullptr;
  std::vector<CoopResult> h(N);
  if (hipMalloc(&d, sizeof(CoopResult) * N) != hipSuccess) return h;
  kern<<<1, N>>>(d, args...);
  (void)hipGetLastError(); (void)hipDeviceSynchronize();
  (void)hipMemcpy(h.data(), d, sizeof(CoopResult) * N, hipMemcpyDeviceToHost);
  (void)hipFree(d);
  return h;
}

/* Run a sync kernel and verify every slot is 1. */
template<typename Kern, typename... Args>
static bool launch_sync(Kern kern, int N, Args... args) {
  int* d = nullptr;
  if (hipMalloc(&d, sizeof(int) * N) != hipSuccess) return false;
  (void)hipMemset(d, 0, sizeof(int) * N);
  kern<<<1, N>>>(d, args...);
  (void)hipGetLastError(); (void)hipDeviceSynchronize();
  std::vector<int> h(N);
  (void)hipMemcpy(h.data(), d, sizeof(int) * N, hipMemcpyDeviceToHost);
  (void)hipFree(d);
  for (int i = 0; i < N; ++i) if (h[i] != 1) return false;
  return true;
}

/* Verify size, num_threads (and optionally rank) in a CoopResult vector.
 * exp_rank(t) returns -1 to skip the rank check for thread t. */
template<typename ExpSize, typename ExpRank>
static void check_coop(const std::vector<CoopResult>& h,
                       ExpSize exp_size, ExpRank exp_rank) {
  const int N = (int)h.size();
  for (int t = 0; t < N; ++t) {
    SCOPED_TRACE("tid=" + std::to_string(t));
    EXPECT_EQ(h[t].size, exp_size(t));
    EXPECT_EQ(h[t].num_threads, h[t].size);
    const int er = exp_rank(t);
    if (er >= 0) EXPECT_EQ(h[t].rank, er);
  }
}

/* Return in-group lane rank for thread t, or -1 to skip rank check. */
static int lane_rank_in_mask(uint64_t mask, int t) {
  if (t < 0 || !((mask >> t) & 1ull)) return -1;
  return __builtin_popcountll(mask & ((1ull << t) - 1ull));
}

/* =====================================================================
 * [B1] ncclCoopAnyInitThread
 * ==================================================================== */
TEST_F(IRDeviceTest, B1_CoopInitThread) {
  /* Launch one warp so we test every lane position.
   * Thread coop: every thread is its own singleton group. */
  auto h = launch_coop_r(k_coop_thread_r, warpSize_);
  check_coop(h,
             [](int)  { return 1; },   /* exp_size */
             [](int)  { return 0; });  /* exp_rank */
}

/* =====================================================================
 * [B2] ncclCoopAnyInitWarp
 * ==================================================================== */
TEST_F(IRDeviceTest, B2_CoopInitWarp) {
  auto h = launch_coop_r(k_coop_warp_r, warpSize_);
  const int ws = warpSize_;
  check_coop(h,
             [ws](int)  { return ws; },
             [ws](int t){ return t % ws; });
}

/* =====================================================================
 * [B3] ncclCoopAnyInitLanes — mask variants (uint64_t lane_mask)
 * ==================================================================== */
TEST_F(IRDeviceTest, B3a_CoopInitLanes_FullMask) {
  const uint64_t mask = ~0ull;
  const int      sz   = warpSize_;
  const int      ws   = warpSize_;
  auto h = launch_coop_r(k_coop_lanes_r, warpSize_, mask);
  check_coop(h,
             [sz](int)  { return sz; },
             [ws, mask](int t) {
               /* nccl::utility::lanemask_lt() is still 32-bit on AMD wave64,
                * so thread_rank() for lanes 32–63 is not lane index today. */
               if (ws >= 64 && t >= 32) return -1;
               return lane_rank_in_mask(mask, t);
             });
}

TEST_F(IRDeviceTest, B3b_CoopInitLanes_SparseMask) {
  const uint64_t mask = 0x00000015ull; /* bits 0, 2, 4 */
  const int      sz   = __builtin_popcountll(mask);
  auto h = launch_coop_r(k_coop_lanes_r, warpSize_, mask);
  check_coop(h,
             [sz](int)  { return sz; },
             [mask](int t) { return lane_rank_in_mask(mask, t); });
}

TEST_F(IRDeviceTest, B3c_CoopInitLanes_SingleBitMask) {
  const uint64_t mask = 0x00000001ull;
  auto h = launch_coop_r(k_coop_lanes_r, warpSize_, mask);
  check_coop(h,
             [](int)  { return 1; },
             [](int t){ return (t == 0) ? 0 : -1; });
}

TEST_F(IRDeviceTest, B3d_CoopInitLanes_UpperLaneMask) {
  if (warpSize_ < 64) GTEST_SKIP() << "requires a 64-lane warp";
  const uint64_t mask = 1ull << 63;
  auto h = launch_coop_r(k_coop_lanes_r, warpSize_, mask);
  check_coop(h,
             [](int)  { return 1; },
             [](int t){ return (t == 63) ? 0 : -1; });
}

TEST_F(IRDeviceTest, B3e_CoopInitLanes_IgnoresNonexistentLanes) {
  const uint64_t mask = 0xffffffff00000000ull;
  const int      sz   = warpSize_ > 32 ? 32 : 0;
  auto h = launch_coop_r(k_coop_lanes_r, warpSize_, mask);
  check_coop(h,
             [sz](int) { return sz; },
             [](int)   { return -1; });
}

/* ncclCoopTile::laneMask() is not reached by the ncclCoopAny tests above.
 * AMD shims discard the mask today; this pins the value the tile returns. */
__global__ void k_coop_tile4_lane_mask(uint64_t* out) {
  ncclCoopTile<4> tile;
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  out[tid] = static_cast<uint64_t>(tile.laneMask());
}

TEST_F(IRDeviceTest, B3f_CoopTileLaneMask_AlignedGroupOfFour) {
  const int n = warpSize_;
  uint64_t* d = nullptr;
  HIP_ASSERT(hipMalloc(&d, sizeof(uint64_t) * n));
  k_coop_tile4_lane_mask<<<1, n>>>(d);
  HIP_ASSERT(hipGetLastError());
  HIP_ASSERT(hipDeviceSynchronize());
  std::vector<uint64_t> got(n);
  HIP_ASSERT(hipMemcpy(got.data(), d, sizeof(uint64_t) * n, hipMemcpyDeviceToHost));
  HIP_ASSERT(hipFree(d));

  const uint64_t window = ~uint64_t(0) >> (64 - n);
  for (int lane = 0; lane < n; ++lane) {
    const uint64_t expect = (window >> (n - 4)) << (lane & -4);
    EXPECT_EQ(got[lane], expect) << "lane " << lane;
  }
}

/* nccl_device_wrapper.h replaces __activemask() with a 32-bit PTX shim on CUDA only.
 * On AMD the native wave-wide mask must survive the include, and ncclCoopCoalesced() is built from it. */
__global__ void k_coop_coalesced_mask(uint64_t* active, uint64_t* coalesced, uint64_t lanes) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  active[tid] = 0;
  coalesced[tid] = 0;
  if ((lanes >> tid) & 1ull) {
    active[tid] = static_cast<uint64_t>(__activemask());
    coalesced[tid] = static_cast<uint64_t>(ncclCoopGetLaneMask(ncclCoopCoalesced()));
  }
}

TEST_F(IRDeviceTest, B3g_CoopCoalesced_PartialWaveActiveLanes) {
  const int n = warpSize_;
  /* wave64: lanes 0-3, 40-47 and 63 (spans the 32-bit boundary). wave32: lanes 0-3, 20-27 and 31. */
  const uint64_t lanes = 0xfull | (0xffull << (n * 5 / 8)) | (1ull << (n - 1));
  uint64_t* dActive = nullptr;
  uint64_t* dCoalesced = nullptr;
  HIP_ASSERT(hipMalloc(&dActive, sizeof(uint64_t) * n));
  HIP_ASSERT(hipMalloc(&dCoalesced, sizeof(uint64_t) * n));
  k_coop_coalesced_mask<<<1, n>>>(dActive, dCoalesced, lanes);
  HIP_ASSERT(hipGetLastError());
  HIP_ASSERT(hipDeviceSynchronize());
  std::vector<uint64_t> active(n);
  std::vector<uint64_t> coalesced(n);
  HIP_ASSERT(hipMemcpy(active.data(), dActive, sizeof(uint64_t) * n, hipMemcpyDeviceToHost));
  HIP_ASSERT(hipMemcpy(coalesced.data(), dCoalesced, sizeof(uint64_t) * n, hipMemcpyDeviceToHost));
  HIP_ASSERT(hipFree(dActive));
  HIP_ASSERT(hipFree(dCoalesced));

  for (int lane = 0; lane < n; ++lane) {
    const uint64_t expect = ((lanes >> lane) & 1ull) ? lanes : 0;
    EXPECT_EQ(active[lane], expect) << "__activemask(), lane " << lane;
    EXPECT_EQ(coalesced[lane], expect) << "ncclCoopCoalesced(), lane " << lane;
  }
}

/* =====================================================================
 * [B4] ncclCoopAnyInitWarpSpan — 1-warp and 2-warp spans
 * rank = threadIdx.x - WARP_SIZE * warp0  (WARP_SIZE == device warpSize)
 * ==================================================================== */
TEST_F(IRDeviceTest, B4a_CoopInitWarpSpan_OneWarp) {
  const int ws = warpSize_;
  auto h = launch_coop_r(k_coop_warpspan_r, warpSize_,
                         /*warp0=*/0, /*nWarps=*/1, /*id=*/0);
  check_coop(h,
             [ws](int)  { return ws; },
             [](int t)  { return t; });
}

TEST_F(IRDeviceTest, B4b_CoopInitWarpSpan_TwoWarp) {
  /* ncclCoopWarpSpan::sync() calls __syncthreads() on AMD, so ALL threads
   * in the CTA must participate. The coop_r kernel is data-only (no sync),
   * so launching 2*warpSize threads is safe. */
  const int N = 2 * warpSize_;
  auto h = launch_coop_r(k_coop_warpspan_r, N,
                         /*warp0=*/0, /*nWarps=*/2, /*id=*/0);
  check_coop(h,
             [N](int)  { return N; },
             [](int t) { return t; });
}

/* =====================================================================
 * [B5] ncclCoopAnyInitCta — two block sizes
 * ==================================================================== */
TEST_F(IRDeviceTest, B5_CoopInitCta) {
  for (int blk : {64, 128}) {
    SCOPED_TRACE("blockDim=" + std::to_string(blk));
    auto h = launch_coop_r(k_coop_cta_r, blk);
    check_coop(h,
               [blk](int) { return blk; },
               [](int t)  { return t;   });
  }
}

/* =====================================================================
 * [B6] ncclCoopSync — one test per coop type
 * ==================================================================== */
TEST_F(IRDeviceTest, B6_CoopSync) {
  /* Thread: every thread syncs its own singleton coop independently. */
  EXPECT_TRUE(launch_sync(k_sync_thread, warpSize_))
      << "ncclCoopSync (Thread) kernel did not complete";

  /* Warp: full warp participates. */
  EXPECT_TRUE(launch_sync(k_sync_warp, warpSize_))
      << "ncclCoopSync (Warp) kernel did not complete";

  /* Lanes (full mask): all lanes in the warp participate. */
  EXPECT_TRUE(launch_sync(k_sync_lanes, warpSize_, ~0ull))
      << "ncclCoopSync (Lanes full mask) kernel did not complete";

  /* WarpSpan (2 warps): __syncthreads() on AMD — all CTA threads must
   * call it, so launch exactly 2*warpSize threads. */
  EXPECT_TRUE(launch_sync(k_sync_warpspan, 2 * warpSize_,
                          /*warp0=*/0, /*nWarps=*/2, /*id=*/0))
      << "ncclCoopSync (WarpSpan 2-warp) kernel did not complete";

  /* CTA: standard __syncthreads(). */
  EXPECT_TRUE(launch_sync(k_sync_cta, 128))
      << "ncclCoopSync (Cta blk=128) kernel did not complete";
}

/* =====================================================================
 * [B7] ncclLsaBarrierSession — structural + skip runtime
 * ==================================================================== */
TEST_F(IRDeviceTest, B7a_LsaBarrierSessionStructural) {
  /* sizeof / alignment checks are compile-time (static_assert at top of
   * file); re-assert at runtime so the case shows up in the summary. */
  EXPECT_GT(sizeof(ncclLsaBarrierSession_C), 0u);
  EXPECT_GE(alignof(ncclLsaBarrierSession_C), 1u);
}

TEST_F(IRDeviceTest, B7b_LsaBarrierSessionRuntime) {
  /* Runtime calls across ranks require a live ncclDevComm with mapped peer
   * resource buffers; without one the constructor dereferences
   * ncclGetResourceBufferLocalPointer() → segfault. B7c covers one rank. */
  GTEST_SKIP() << "multi-rank ncclLsaBarrierSession{Init,Arrive,Wait,Sync} "
                  "require a live ncclDevComm (not set up here)";
}

/* [B7c] A session reads its epoch from the barrier's state word on Init and
 * counts it up on every Sync; Destroy writes it back, so the next session on
 * the same handle and index starts where this one stopped. A one-rank team
 * touches no peer inbox, so a stand-in ncclDevComm whose resource window is a
 * plain device buffer is enough: ncclGetResourceBufferLocalPointer only adds
 * the handle's 128-byte blocks to lsaFlatBase.
 *
 * The weak fallback keeps the device link working when the thunk does not
 * resolve from the bitcode (not exported, or declared without NCCL_IR_EXPORT
 * and so with C++ linkage); it counts its calls, and the epoch check fails. */
__device__ unsigned int lsaDestroyFallbackCalls;
__device__ __attribute__((weak)) void ncclLsaBarrierSessionDestroy(ncclLsaBarrierSession_C*) {
  atomicAdd(&lsaDestroyFallbackCalls, 1u);
}

constexpr int      kLsaBarriers   = 4;
constexpr uint32_t kLsaIndex      = 2;
constexpr int      kLsaEpochWord  = kLsaBarriers + kLsaIndex;  /* unicast epoch: state[nBarriers + index] */
constexpr int      kLsaStateWords = 128 / sizeof(uint32_t);    /* one resource block, bufHandle 0 */

__global__ void k_lsa_barrier_session(uint32_t* state, int nSyncs, bool destroy) {
  ncclDevComm comm{};
  comm.nRanks = comm.lsaSize = 1;
  comm.resourceWindow_inlined.lsaFlatBase = reinterpret_cast<char*>(state);
  ncclLsaBarrierHandle handle{};
  handle.nBarriers = kLsaBarriers;
  ncclCoopAny coop;
  ncclCoopAnyInitThread(&coop);
  alignas(ncclLsaBarrierSession_C) unsigned char storage[sizeof(ncclLsaBarrierSession_C)];
  ncclLsaBarrierSession_C* session = reinterpret_cast<ncclLsaBarrierSession_C*>(storage);
  ncclLsaBarrierSessionInit(session, coop, comm, ncclTeam{1, 0, 1}, handle, kLsaIndex);
  for (int i = 0; i < nSyncs; ++i) ncclLsaBarrierSessionSync(session, coop, cuda::memory_order_relaxed);
  if (destroy) ncclLsaBarrierSessionDestroy(session);
}

TEST_F(IRDeviceTest, B7c_LsaBarrierSessionDestroyPersistsEpoch) {
  constexpr uint32_t kEpoch0 = 1000, kFill = 0xA5A5A5A5u;
  std::vector<uint32_t> state(kLsaStateWords, kFill);
  state[kLsaEpochWord] = kEpoch0;
  uint32_t* d = nullptr;
  HIP_ASSERT(hipMalloc(&d, sizeof(uint32_t) * kLsaStateWords));
  HIP_ASSERT(hipMemcpy(d, state.data(), sizeof(uint32_t) * kLsaStateWords, hipMemcpyHostToDevice));
  const unsigned int zero = 0;
  HIP_ASSERT(hipMemcpyToSymbol(HIP_SYMBOL(lsaDestroyFallbackCalls), &zero, sizeof zero));

  struct Step { int nSyncs; bool destroy; uint32_t epoch; const char* what; };
  const Step steps[] = {
    {3, false, kEpoch0,     "Init and 3 Syncs without Destroy leave the state word"},
    {3, true,  kEpoch0 + 3, "Destroy persists the epoch after 3 Syncs"},
    {2, true,  kEpoch0 + 5, "the next session starts from the persisted epoch"},
  };
  for (const Step& s : steps) {
    SCOPED_TRACE(s.what);
    k_lsa_barrier_session<<<1, 1>>>(d, s.nSyncs, s.destroy);
    HIP_ASSERT(hipGetLastError());
    HIP_ASSERT(hipDeviceSynchronize());
    HIP_ASSERT(hipMemcpy(state.data(), d, sizeof(uint32_t) * kLsaStateWords, hipMemcpyDeviceToHost));
    EXPECT_EQ(state[kLsaEpochWord], s.epoch);
    for (int w = 0; w < kLsaStateWords; ++w) {
      if (w != kLsaEpochWord) EXPECT_EQ(state[w], kFill) << "state word " << w << " changed";
    }
  }
  unsigned int fallbackCalls = 0;
  HIP_ASSERT(hipMemcpyFromSymbol(&fallbackCalls, HIP_SYMBOL(lsaDestroyFallbackCalls), sizeof fallbackCalls));
  HIP_ASSERT(hipFree(d));
  EXPECT_EQ(fallbackCalls, 0u)
      << "the weak fallback ran: librccl_device.bc does not export ncclLsaBarrierSessionDestroy, "
         "or nccl_device_wrapper.h declares it without NCCL_IR_EXPORT";
}

/* [B7d] B7c with a multi-thread coop. Destroy writes the epoch on coop thread 0 and then syncs the coop, so
 * every thread has the persisted epoch when it returns. The first wave sleeps before Destroy: a Destroy that
 * lost its final sync would let the other waves of the CTA read the old epoch. */
__global__ void k_lsa_barrier_session_coop(uint32_t* state, uint32_t* seen, int nSyncs, bool cta) {
  ncclDevComm comm{};
  comm.nRanks = comm.lsaSize = 1;
  comm.resourceWindow_inlined.lsaFlatBase = reinterpret_cast<char*>(state);
  ncclLsaBarrierHandle handle{};
  handle.nBarriers = kLsaBarriers;
  ncclCoopAny coop;
  if (cta) ncclCoopAnyInitCta(&coop); else ncclCoopAnyInitWarp(&coop);
  alignas(ncclLsaBarrierSession_C) unsigned char storage[sizeof(ncclLsaBarrierSession_C)];
  ncclLsaBarrierSession_C* session = reinterpret_cast<ncclLsaBarrierSession_C*>(storage);
  ncclLsaBarrierSessionInit(session, coop, comm, ncclTeam{1, 0, 1}, handle, kLsaIndex);
  for (int i = 0; i < nSyncs; ++i) ncclLsaBarrierSessionSync(session, coop, cuda::memory_order_relaxed);
  if (threadIdx.x < warpSize) {
    for (long long t0 = wall_clock64(); wall_clock64() - t0 < 100000;) {}  /* ~1 ms at 100 MHz */
  }
  ncclLsaBarrierSessionDestroy(session);
  seen[threadIdx.x] = reinterpret_cast<volatile uint32_t*>(state)[kLsaEpochWord];
}

TEST_F(IRDeviceTest, B7d_LsaBarrierSessionDestroyMultiThreadCoop) {
  constexpr uint32_t kEpoch0 = 1000, kFill = 0xA5A5A5A5u, kSyncs = 3;
  constexpr int kCtaThreads = 128;
  uint32_t *d = nullptr, *dSeen = nullptr;
  HIP_ASSERT(hipMalloc(&d, sizeof(uint32_t) * kLsaStateWords));
  HIP_ASSERT(hipMalloc(&dSeen, sizeof(uint32_t) * kCtaThreads));
  const unsigned int zero = 0;
  HIP_ASSERT(hipMemcpyToSymbol(HIP_SYMBOL(lsaDestroyFallbackCalls), &zero, sizeof zero));

  /* One wave runs in lockstep, so only the CTA case, several waves, can see a missing final sync. */
  struct Case { bool cta; int nThreads; const char* what; };
  const Case cases[] = {
    {false, warpSize_,   "warp coop, one wave"},
    {true,  kCtaThreads, "CTA coop, 128 threads"},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.what);
    std::vector<uint32_t> state(kLsaStateWords, kFill), seen(kCtaThreads, 0);
    state[kLsaEpochWord] = kEpoch0;
    HIP_ASSERT(hipMemcpy(d, state.data(), sizeof(uint32_t) * kLsaStateWords, hipMemcpyHostToDevice));
    HIP_ASSERT(hipMemcpy(dSeen, seen.data(), sizeof(uint32_t) * kCtaThreads, hipMemcpyHostToDevice));
    k_lsa_barrier_session_coop<<<1, c.nThreads>>>(d, dSeen, kSyncs, c.cta);
    HIP_ASSERT(hipGetLastError());
    HIP_ASSERT(hipDeviceSynchronize());
    HIP_ASSERT(hipMemcpy(state.data(), d, sizeof(uint32_t) * kLsaStateWords, hipMemcpyDeviceToHost));
    HIP_ASSERT(hipMemcpy(seen.data(), dSeen, sizeof(uint32_t) * kCtaThreads, hipMemcpyDeviceToHost));
    EXPECT_EQ(state[kLsaEpochWord], kEpoch0 + kSyncs);
    for (int w = 0; w < kLsaStateWords; ++w) {
      if (w != kLsaEpochWord) EXPECT_EQ(state[w], kFill) << "state word " << w << " changed";
    }
    int stale = 0;
    for (int t = 0; t < c.nThreads; ++t) stale += (seen[t] != kEpoch0 + kSyncs);
    EXPECT_EQ(stale, 0) << stale << " of " << c.nThreads
                        << " threads read the old epoch after Destroy returned";
  }
  unsigned int fallbackCalls = 0;
  HIP_ASSERT(hipMemcpyFromSymbol(&fallbackCalls, HIP_SYMBOL(lsaDestroyFallbackCalls), sizeof fallbackCalls));
  HIP_ASSERT(hipFree(d));
  HIP_ASSERT(hipFree(dSeen));
  EXPECT_EQ(fallbackCalls, 0u) << "the weak fallback ran: see B7c";
}

/* [B7e] ncclLsaBarrierSessionInitH_P takes the team as {nRanks, rank, stride} and the handle by pointer. The
 * team's three fields differ, so a swap shows in the session's team, and the epoch it read shows the handle and
 * index arrived. Init reads only this rank's state word, so a four-rank team needs no peers. */
__global__ void k_lsa_barrier_session_inith(uint32_t* state, int* out) {
  ncclDevComm comm{};
  comm.nRanks = comm.lsaSize = 4;
  comm.rank = comm.lsaRank = 1;
  comm.resourceWindow_inlined.lsaFlatBase = reinterpret_cast<char*>(state);
  ncclLsaBarrierHandle handle{};
  handle.nBarriers = kLsaBarriers;
  ncclCoopAny coop;
  ncclCoopAnyInitThread(&coop);
  alignas(ncclLsaBarrierSession_C) unsigned char storage[sizeof(ncclLsaBarrierSession_C)];
  ncclLsaBarrierSession_C* session = reinterpret_cast<ncclLsaBarrierSession_C*>(storage);
  ncclLsaBarrierSessionInitH_P(session, &coop, &comm, 4, 1, 2, &handle, kLsaIndex);
  out[0] = session->bar.team.nRanks;
  out[1] = session->bar.team.rank;
  out[2] = session->bar.team.stride;
  out[3] = (int)session->bar.index;
  out[4] = (int)session->bar.epoch;
}

TEST_F(IRDeviceTest, B7e_LsaBarrierSessionInitHTeamOrder) {
  constexpr uint32_t kEpoch0 = 1000, kFill = 0xA5A5A5A5u;
  constexpr int N = 5;
  std::vector<uint32_t> state(kLsaStateWords, kFill);
  state[kLsaEpochWord] = kEpoch0;
  uint32_t* d = nullptr;
  int* dOut = nullptr;
  HIP_ASSERT(hipMalloc(&d, sizeof(uint32_t) * kLsaStateWords));
  HIP_ASSERT(hipMalloc(&dOut, sizeof(int) * N));
  HIP_ASSERT(hipMemcpy(d, state.data(), sizeof(uint32_t) * kLsaStateWords, hipMemcpyHostToDevice));
  HIP_ASSERT(hipMemset(dOut, 0xFF, sizeof(int) * N));
  k_lsa_barrier_session_inith<<<1, 1>>>(d, dOut);
  HIP_ASSERT(hipGetLastError());
  HIP_ASSERT(hipDeviceSynchronize());
  int got[N] = {};
  HIP_ASSERT(hipMemcpy(got, dOut, sizeof got, hipMemcpyDeviceToHost));
  HIP_ASSERT(hipFree(d));
  HIP_ASSERT(hipFree(dOut));

  EXPECT_EQ(got[0], 4) << "team.nRanks";
  EXPECT_EQ(got[1], 1) << "team.rank";
  EXPECT_EQ(got[2], 2) << "team.stride";
  EXPECT_EQ(got[3], (int)kLsaIndex) << "index";
  EXPECT_EQ(got[4], (int)kEpoch0) << "epoch read from state[nBarriers + index]";
}

/* =====================================================================
 * [C] Bucket-C symbol link/export coverage
 *
 * The structural cases (C1a/C2a) only touch the session *structs*, and the
 * runtime cases (C1b/C2b) are SKIPPED because they need a live ncclDevComm +
 * GIN net. To still cover the seven exported *functions* themselves, this
 * kernel takes the device address of each thunk and stores it. Storing the
 * pointer value (not a folded != nullptr) forces the consumer -> bitcode
 * relocation for every symbol, so a missing/renamed/internalized export makes
 * the device link fail or yields a null address here — without invoking the
 * functions (which would require live resources).
 * ==================================================================== */
__global__ void k_bucketC_symbol_addrs(uint64_t* out) {
  out[0] = (uint64_t)(uintptr_t)(void*)&ncclGinBarrierSessionInit;
  out[1] = (uint64_t)(uintptr_t)(void*)&ncclGinBarrierSessionSync;
  out[2] = (uint64_t)(uintptr_t)(void*)&ncclBarrierSessionInit;
  out[3] = (uint64_t)(uintptr_t)(void*)&ncclBarrierSessionSync;
  out[4] = (uint64_t)(uintptr_t)(void*)&ncclGinBarrierSessionDestroy;
  out[5] = (uint64_t)(uintptr_t)(void*)&ncclBarrierSessionDestroy;
  out[6] = (uint64_t)(uintptr_t)(void*)&ncclGinBarrierSessionInitAllContexts;
}

TEST_F(IRDeviceTest, C0_BucketCSymbolsLinkable) {
  constexpr int N = 7;
  uint64_t* d = nullptr;
  HIP_ASSERT(hipMalloc(&d, sizeof(uint64_t) * N));
  HIP_ASSERT(hipMemset(d, 0, sizeof(uint64_t) * N));
  k_bucketC_symbol_addrs<<<1, 1>>>(d);
  HIP_ASSERT(hipGetLastError());
  HIP_ASSERT(hipDeviceSynchronize());

  uint64_t got[N] = {};
  HIP_ASSERT(hipMemcpy(got, d, sizeof got, hipMemcpyDeviceToHost));
  HIP_ASSERT(hipFree(d));

  const char* names[N] = {
      "ncclGinBarrierSessionInit",    "ncclGinBarrierSessionSync",
      "ncclBarrierSessionInit",       "ncclBarrierSessionSync",
      "ncclGinBarrierSessionDestroy", "ncclBarrierSessionDestroy",
      "ncclGinBarrierSessionInitAllContexts"};
  for (int i = 0; i < N; ++i) {
    SCOPED_TRACE(names[i]);
    EXPECT_NE(got[i], 0ull) << names[i] << " did not resolve from the bitcode";
  }
}

/* =====================================================================
 * [C1] ncclGinBarrierSession — structural + skip runtime
 * ==================================================================== */
TEST_F(IRDeviceTest, C1a_GinBarrierSessionStructural) {
  /* Mirrors B7a: the sizeof / alignof static_asserts at the top of the file
   * fire at compile time; re-assert at runtime so the case appears in the
   * summary and proves bucket [C]'s ncclGinBarrierSession_C is instantiated. */
  EXPECT_GT(sizeof(ncclGinBarrierSession_C), 0u);
  EXPECT_GE(alignof(ncclGinBarrierSession_C), 1u);
}

TEST_F(IRDeviceTest, C1b_GinBarrierSessionRuntime) {
  /* ncclGinBarrierSessionInit takes an ncclGin_C, ncclTeam and
   * ncclGinBarrierHandle bound to live GPU-Initiated-Networking resources;
   * ncclGinBarrierSessionSync then issues network fences against them. Both
   * require a live ncclDevComm with an established GIN connection, which is
   * not available in this standalone device-API test. */
  GTEST_SKIP() << "ncclGinBarrierSession{Init,Sync} require a live ncclDevComm "
                  "+ GIN network resources (not set up here)";
}

/* A stand-in ncclDevComm with one GIN proxy connection. Constructing ncclGin_C reads only the devcomm's
 * connection fields, and a GIN barrier session's constructor adds only the backend's barrier options, which the
 * proxy backend returns without touching memory. So the _P session inits can run with no network. */
__device__ void ginStandInComm(ncclDevComm* comm, int nRanks, int rank, int lsaSize, int lsaRank) {
  comm->nRanks = nRanks;
  comm->rank = rank;
  comm->lsaSize = lsaSize;
  comm->lsaRank = lsaRank;
  comm->ginConnectionCount = 1;
  comm->ginConnectionStride = 1;
  comm->ginNetDeviceTypes[0] = NCCL_NET_DEVICE_GIN_PROXY;
}

/* The proxy backend's barrier signal slots per barrier instance. */
constexpr int ginProxyBarrierSlots(int nRanks) { return ncclGinBarrierSlots(NCCL_GIN_BARRIER_DEFAULT, nRanks); }

/* [C1c] ncclGinBarrierSessionInit_P takes the team as {nRanks, rank, stride} and the handle as {signal0, unused}.
 * The team's three fields differ, so a swap shows in the session's team, and the session's first signal,
 * signal0 + index * slots, shows the handle and index arrived. */
constexpr int kGinTeamNRanks = 5, kGinTeamRank = 2, kGinTeamStride = 3;
constexpr unsigned int kGinSignal0 = 40, kGinUnused = 9, kGinIndex = 1;

__global__ void k_gin_barrier_session_init_p(int* out) {
  ncclDevComm comm{};
  ginStandInComm(&comm, 8, 2, 1, 0);
  alignas(ncclGin_C) unsigned char netStorage[sizeof(ncclGin_C)];
  ncclGin_C* net = reinterpret_cast<ncclGin_C*>(netStorage);
  ncclGin_C_init_P(net, ncclGin_BackendMaskAll(), &comm, /*contextIndex=*/0);
  ncclCoopAny coop;
  ncclCoopAnyInitThread(&coop);
  alignas(ncclGinBarrierSession_C) unsigned char storage[sizeof(ncclGinBarrierSession_C)];
  ncclGinBarrierSession_C* session = reinterpret_cast<ncclGinBarrierSession_C*>(storage);
  ncclGinBarrierSessionInit_P(session, &coop, net, kGinTeamNRanks, kGinTeamRank, kGinTeamStride, kGinSignal0,
                              kGinUnused, kGinIndex);
  out[0] = session->bar.team.nRanks;
  out[1] = session->bar.team.rank;
  out[2] = session->bar.team.stride;
  out[3] = (int)session->bar.handle.signal0;
  out[4] = (int)session->bar.handle.unused;
  out[5] = session->bar.index;
  out[6] = (int)session->bar.signal;
  ncclGinBarrierSessionDestroy(session);
}

TEST_F(IRDeviceTest, C1c_GinBarrierSessionInitPTeamOrder) {
  constexpr int N = 7;
  int* dOut = nullptr;
  HIP_ASSERT(hipMalloc(&dOut, sizeof(int) * N));
  HIP_ASSERT(hipMemset(dOut, 0xFF, sizeof(int) * N));
  k_gin_barrier_session_init_p<<<1, 1>>>(dOut);
  HIP_ASSERT(hipGetLastError());
  HIP_ASSERT(hipDeviceSynchronize());
  int got[N] = {};
  HIP_ASSERT(hipMemcpy(got, dOut, sizeof got, hipMemcpyDeviceToHost));
  HIP_ASSERT(hipFree(dOut));

  EXPECT_EQ(got[0], kGinTeamNRanks) << "team.nRanks";
  EXPECT_EQ(got[1], kGinTeamRank) << "team.rank";
  EXPECT_EQ(got[2], kGinTeamStride) << "team.stride";
  EXPECT_EQ(got[3], (int)kGinSignal0) << "handle.signal0";
  EXPECT_EQ(got[4], (int)kGinUnused) << "handle.unused";
  EXPECT_EQ(got[5], (int)kGinIndex) << "index";
  EXPECT_EQ(got[6], (int)(kGinSignal0 + kGinIndex * ginProxyBarrierSlots(kGinTeamNRanks))) << "signal";
}

/* =====================================================================
 * [C2] ncclBarrierSession (composite inner-LSA + outer-GIN) — structural
 *      + skip runtime
 * ==================================================================== */
TEST_F(IRDeviceTest, C2a_BarrierSessionStructural) {
  EXPECT_GT(sizeof(ncclBarrierSession_C), 0u);
  EXPECT_GE(alignof(ncclBarrierSession_C), 1u);
}

TEST_F(IRDeviceTest, C2b_BarrierSessionRuntime) {
  /* The composite barrier wires together an inner LSA barrier and an outer
   * GIN barrier (inner/outer teams, an ncclLsaBarrierHandle, an
   * ncclGinBarrierHandle and an ncclGin_C), so it needs everything B7b and
   * C1b need at once: a live ncclDevComm plus GIN network resources. */
  GTEST_SKIP() << "ncclBarrierSession{Init,Sync} require a live ncclDevComm "
                  "+ GIN network resources (not set up here)";
}

/* [C2c] ncclBarrierSessionInit_P takes the inner and outer teams as {nRanks, rank, stride} and the outer handle as
 * {signal0, unused}. The six team fields all differ, so a swap within a team or between the teams shows in the
 * session. The inner LSA session reads its epoch through the inner handle, as in B7e, and Init_P builds no dense
 * GIN barrier. */
constexpr int kInnerNRanks = 4, kInnerRank = 1, kInnerStride = 2;
constexpr int kOuterNRanks = 6, kOuterRank = 3, kOuterStride = 5;
constexpr unsigned int kOuterSignal0 = 100, kOuterUnused = 7;

__global__ void k_barrier_session_init_p(uint32_t* state, int* out) {
  ncclDevComm comm{};
  ginStandInComm(&comm, 24, 13, 4, 1);
  comm.resourceWindow_inlined.lsaFlatBase = reinterpret_cast<char*>(state);
  alignas(ncclGin_C) unsigned char netStorage[sizeof(ncclGin_C)];
  ncclGin_C* net = reinterpret_cast<ncclGin_C*>(netStorage);
  ncclGin_C_init_P(net, ncclGin_BackendMaskAll(), &comm, /*contextIndex=*/0);
  ncclLsaBarrierHandle innerBar{};
  innerBar.nBarriers = kLsaBarriers;
  ncclCoopAny coop;
  ncclCoopAnyInitThread(&coop);
  alignas(ncclBarrierSession_C) unsigned char storage[sizeof(ncclBarrierSession_C)];
  ncclBarrierSession_C* session = reinterpret_cast<ncclBarrierSession_C*>(storage);
  ncclBarrierSessionInit_P(session, &coop, kInnerNRanks, kInnerRank, kInnerStride, kOuterNRanks, kOuterRank,
                           kOuterStride, net, &innerBar, kOuterSignal0, kOuterUnused, kLsaIndex);
  auto const& inner = session->bar.innerLsaBar;
  auto const& outer = session->bar.outerRailGinBar;
  out[0] = inner.thing.team.nRanks;
  out[1] = inner.thing.team.rank;
  out[2] = inner.thing.team.stride;
  out[3] = outer.thing.team.nRanks;
  out[4] = outer.thing.team.rank;
  out[5] = outer.thing.team.stride;
  out[6] = (int)outer.thing.handle.signal0;
  out[7] = (int)outer.thing.handle.unused;
  out[8] = (int)outer.thing.signal;
  out[9] = inner.thing.index;
  out[10] = outer.thing.index;
  out[11] = (int)inner.thing.epoch;
  out[12] = session->bar.gin.present;
  out[13] = inner.present;
  out[14] = outer.present;
  out[15] = session->bar.outerDenseGinBar.present;
  ncclBarrierSessionDestroy(session);
}

TEST_F(IRDeviceTest, C2c_BarrierSessionInitPTeamOrder) {
  constexpr uint32_t kEpoch0 = 2000, kFill = 0xA5A5A5A5u;
  constexpr int N = 16;
  std::vector<uint32_t> state(kLsaStateWords, kFill);
  state[kLsaEpochWord] = kEpoch0;
  uint32_t* d = nullptr;
  int* dOut = nullptr;
  HIP_ASSERT(hipMalloc(&d, sizeof(uint32_t) * kLsaStateWords));
  HIP_ASSERT(hipMalloc(&dOut, sizeof(int) * N));
  HIP_ASSERT(hipMemcpy(d, state.data(), sizeof(uint32_t) * kLsaStateWords, hipMemcpyHostToDevice));
  HIP_ASSERT(hipMemset(dOut, 0xFF, sizeof(int) * N));
  k_barrier_session_init_p<<<1, 1>>>(d, dOut);
  HIP_ASSERT(hipGetLastError());
  HIP_ASSERT(hipDeviceSynchronize());
  int got[N] = {};
  HIP_ASSERT(hipMemcpy(got, dOut, sizeof got, hipMemcpyDeviceToHost));
  HIP_ASSERT(hipFree(d));
  HIP_ASSERT(hipFree(dOut));

  EXPECT_EQ(got[0], kInnerNRanks) << "inner team.nRanks";
  EXPECT_EQ(got[1], kInnerRank) << "inner team.rank";
  EXPECT_EQ(got[2], kInnerStride) << "inner team.stride";
  EXPECT_EQ(got[3], kOuterNRanks) << "outer team.nRanks";
  EXPECT_EQ(got[4], kOuterRank) << "outer team.rank";
  EXPECT_EQ(got[5], kOuterStride) << "outer team.stride";
  EXPECT_EQ(got[6], (int)kOuterSignal0) << "outer handle.signal0";
  EXPECT_EQ(got[7], (int)kOuterUnused) << "outer handle.unused";
  EXPECT_EQ(got[8], (int)(kOuterSignal0 + kLsaIndex * ginProxyBarrierSlots(kOuterNRanks))) << "outer signal";
  EXPECT_EQ(got[9], (int)kLsaIndex) << "inner index";
  EXPECT_EQ(got[10], (int)kLsaIndex) << "outer index";
  EXPECT_EQ(got[11], (int)kEpoch0) << "inner epoch read from state[nBarriers + index]";
  EXPECT_EQ(got[12], 1) << "gin present";
  EXPECT_EQ(got[13], 1) << "inner LSA barrier present";
  EXPECT_EQ(got[14], 1) << "outer rail GIN barrier present";
  EXPECT_EQ(got[15], 0) << "outer dense GIN barrier present: Init_P builds none";
}
