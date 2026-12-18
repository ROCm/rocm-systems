/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Pure (no-GPU, no-RCCL) policy logic for the GIN-SDMA hybrid Broadcast design
// (broadcast.cu, deviceImpl == 3). Single source of truth for:
//   - the LSA<->GIN threshold + LL-cap env resolution,
//   - the tier-selection predicates the device kernels branch on (LL / LSA /
//     flat GIN / scatter+allgather / pipelined ring),
//   - the scatter/ring chunk + alignment math, and
//   - the devComm signal-count computation.
//
// Every function here is free of `ncclDevComm`, GPU intrinsics and getenv() so
// it can be (a) unit-tested on the host with GoogleTest and (b) called from the
// __global__ kernels so the SAME decision code runs on device. Attributes are
// guarded (GIN_SDMA_HOST_ONLY) so the header also compiles as plain host C++ in
// the test binary.
//
// This header intentionally lives in `namespace gin_sdma` next to the backend
// put-segmentation policy (nccl_device/gin/anvil_sdma/gin_anvil_sdma_put_policy.h,
// also `namespace gin_sdma`). Namespaces are open, so the two coexist as long as
// no symbol is defined twice: the shared kGinPutMaxBytes / kGinSdmaSafeCopyBytes /
// ginPutSegment* live in the put-policy header and are NOT redefined here.
//
// Every default below carries the measurement it came from in the comment above
// it (platform, date, and the numbers on both sides of the crossover), so the
// basis for each threshold is readable here rather than in an external document.

#ifndef GIN_SDMA_BROADCAST_POLICY_H_
#define GIN_SDMA_BROADCAST_POLICY_H_

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

// The device kernels get __host__ __device__; plain host builds (and the host
// unit test, which defines GIN_SDMA_HOST_ONLY) get no attribute so the header
// compiles as ordinary C++ with no device codegen. Guarded with #ifndef so it
// does not clash with the identical definition in gin_anvil_sdma_put_policy.h
// when both headers are pulled into the same device TU (broadcast.cu).
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(GIN_SDMA_HOST_ONLY)
#ifndef GIN_SDMA_HD
#define GIN_SDMA_HD __host__ __device__
#endif
#else
#ifndef GIN_SDMA_HD
#define GIN_SDMA_HD
#endif
#endif

namespace gin_sdma {

// Sentinel meaning "env var unset/empty/unparseable" (mirrors
// TEST_SDMA_THRESHOLD_UNSET in common.h so the two agree).
#ifndef GIN_SDMA_KTHRESHOLDUNSET_DEFINED
#define GIN_SDMA_KTHRESHOLDUNSET_DEFINED 1
static constexpr size_t kThresholdUnset = (size_t)-1;
#endif

// ---- Design constants (single source of truth; broadcast.cu aliases these) ----

// Broadcast LSA<->GIN default; compared against the full message bytes.
static constexpr size_t kBroadcastSdmaThresholdDefault = 262144;        // 256 KiB
// Broadcast scatter+allgather (large tier) default; 0 disables the tier.
static constexpr size_t kBroadcastScatterAgMinDefault  = 2ull * 1024 * 1024;  // 2 MiB
// Broadcast LL fast path: compile ceiling + default runtime cutover.
static constexpr size_t kBroadcastLLMaxBytes           = 65536;         // 64 KiB
static constexpr size_t kBroadcastLLDefaultMaxBytes    = 2048;          // 2 KiB
// Broadcast pipelined-ring (large tier) minimum; 0 disables. Enabled by default
// at the SAG crossover (~32 MiB): below it the (N-1)-hop pipeline over tiny
// per-CTA slices collapses (ring 16M 98 << SAG 145), above it the ring is the
// best GIN option and beats host from 256 MiB up. Checked before SAG; SAG stays
// the opt-out fallback (NCCL_GIN_ANVIL_BCAST_RING_MIN_BYTES=0).
static constexpr size_t kBroadcastRingMinDefault       = 32ull * 1024 * 1024;  // 32 MiB
// Target bytes per ring pipeline chunk, sized PER CTA (see bcastRingChunks): the
// ring is an (N-1)-hop pipeline whose fill/drain efficiency is C/(C+N-1), so the
// depth must be large. A chunk-depth sweep (8x MI355X, 2G, 128 CTAs) rises
// monotonically past the old 64 cap (32ch 322, 64ch 350), so the cap is raised
// to 256 and the count targets ~64 KiB per chunk per CTA.
static constexpr size_t kBroadcastRingTargetChunk      = 64ull * 1024;  // 64 KiB per CTA
static constexpr int    kBroadcastRingMaxChunks        = 256;
static constexpr int    kBroadcastRingMinChunks        = 16;            // fill the pipeline past the N-1 cost

// ---------------------------- env / threshold ----------------------------

// Parse a size string ("123", "4K", "2M", "1G"; decimal only, optional single
// binary suffix). Returns kThresholdUnset for null/empty/negative/non-numeric
// input.
// Pure: takes the raw string so it is testable without touching the process
// environment. (common.h::testParseSdmaThresholdEnv = this on getenv(name).)
inline size_t parseSize(const char* v) {
  // strtoull() accepts a leading '-' and wraps it into a huge unsigned value,
  // which would read as a ~16 EiB threshold and silently pin every message to
  // the LSA tier. Reject the sign before parsing. strtoull also skips leading
  // whitespace before the sign, so trim it first (" -4K" must not slip through).
  if (v == nullptr) return kThresholdUnset;
  while (*v == ' ' || *v == '\t') v++;
  if (v[0] == '\0' || v[0] == '-') return kThresholdUnset;
  char* end = nullptr;
  unsigned long long val = strtoull(v, &end, 10);
  if (end == v) return kThresholdUnset;  // no digits consumed
  // strtoull saturates at ULLONG_MAX on overflow instead of failing, and the
  // suffix multiply below can wrap a merely-large value back down to a small
  // one. Either way the caller would get a plausible-looking threshold that
  // silently mis-tiers every message, so treat both as unparseable.
  const unsigned long long kMaxU64 = (unsigned long long)-1;
  if (val == kMaxU64) return kThresholdUnset;
  if (*end) {  // trailing suffix char (end is always set by strtoull)
    unsigned long long mult = 1ULL;
    switch (*end) {
      case 'k': case 'K': mult = 1024ULL; break;
      case 'm': case 'M': mult = 1024ULL * 1024ULL; break;
      case 'g': case 'G': mult = 1024ULL * 1024ULL * 1024ULL; break;
      default: break;  // unknown suffix ignored (matches common.h)
    }
    if (mult > 1ULL && val > kMaxU64 / mult) return kThresholdUnset;
    val *= mult;
  }
  return (size_t)val;
}

// Resolve a collective LSA<->GIN threshold from already-parsed candidates:
//   1. collective-specific value, if set;
//   2. shared NCCL_GIN_ANVIL_SDMA_THRESHOLD value, if set (global force knob);
//   3. the collective default.
GIN_SDMA_HD inline size_t resolveThreshold(size_t collVal, size_t sharedVal,
                                           size_t collDefault) {
  if (collVal != kThresholdUnset) return collVal;
  if (sharedVal != kThresholdUnset) return sharedVal;
  return collDefault;
}

// Resolve an LL cutover cap from an already-parsed env value:
//   unset -> unsetDefault (Broadcast: 2 KiB),
//   then clamp to the compile ceiling, then round down to 8 bytes.
GIN_SDMA_HD inline size_t resolveLLCap(size_t envVal, size_t unsetDefault,
                                       size_t maxCap) {
  size_t cap = (envVal == kThresholdUnset) ? unsetDefault : envVal;
  if (cap > maxCap) cap = maxCap;
  return (cap / 8) * 8;
}

// True when gcnArchName (hipDeviceProp_t::gcnArchName) is arch up to its end or a
// feature/variant suffix (':' or '-'), so "gfx1250" matches "gfx1250-strict" and
// "gfx942" matches "gfx942:sramecc+:xnack-", but "gfx94" matches neither.
inline bool gcnArchMatches(const char* gcnArchName, const char* arch) {
  if (!gcnArchName || !arch) return false;
  const char* a = arch;
  const char* g = gcnArchName;
  while (*a && *a == *g) { a++; g++; }
  return *a == '\0' && (*g == '\0' || *g == ':' || *g == '-');
}

// ------------------------------- Broadcast -------------------------------

// Host gate: use the scatter+allgather large tier instead of the flat/LSA/LL
// hybrid. Requires SAG enabled, >=2 ranks, message at/above the cutover, and at
// least one element per rank (the scatter needs a non-empty slice each).
GIN_SDMA_HD inline bool bcastUseScatterAllgather(size_t msgBytes, size_t count,
                                                 int nRanks, size_t sagMin) {
  return sagMin != 0 && nRanks >= 2 && msgBytes >= sagMin &&
         count >= (size_t)nRanks;
}

// Host gate: use the pipelined-ring large tier (highest priority when enabled).
// Gated by ringMin (NCCL_GIN_ANVIL_BCAST_RING_MIN_BYTES); needs >=2 ranks,
// message at/above the cutover, and count >= nRanks so every ring chunk is
// non-empty on every rank.
//
// lsaSize is devComm.lsaSize, and it must cover the whole world for the ring to
// be legal. Unlike the SAG and flat tiers, which move data with
// gin.put(ncclTeamWorld(...)) and therefore work over the network, the ring
// forwards with direct peer stores through ncclGetLsaPointer(recvwin, off,
// nextRank) and synchronizes with an LSA-team barrier. nextRank comes from the
// world ring order, so it is a WORLD rank index handed to an API that expects an
// LSA peer index. When the LSA team is smaller than the world those two indices
// stop agreeing: the store lands on the wrong peer, or out of the team entirely,
// and the LSA barrier never covers the ranks the ring spans. Requiring
// lsaSize == nRanks makes the two index spaces identical, which is the only
// configuration where the existing code is correct.
GIN_SDMA_HD inline bool bcastUseRing(size_t msgBytes, size_t count,
                                     int nRanks, int lsaSize, size_t ringMin) {
  return ringMin != 0 && nRanks >= 2 && lsaSize == nRanks &&
         msgBytes >= ringMin && count >= (size_t)nRanks;
}

// Flow-ring large tier: a multi-channel ring built on the device Flow API (LSA
// only), one channel per CTA. Each hop writes into the next rank's per-channel
// FIFO and signals it point to point, so unlike the SM ring no step waits on a
// team-wide barrier. Off unless NCCL_GIN_ANVIL_BCAST_FLOW_MIN_BYTES is set, since
// it provisions ctas * kBroadcastFlowFifoSlots * chunk bytes of FIFO per rank,
// 512 MiB with the defaults.
// The FIFO is reached with peer pointers from the world ring order, so the LSA
// team must cover the world (see bcastUseRing).
//
// Defaults from a 4x MI455X sweep (float, out-of-place, December 2026). 128
// channels with 512 KiB slots beat the default -D 3 tiers at every size from
// 1 MiB to 1 GiB: 1 MiB 37 vs 62 us, 16 MiB 64 vs 139, 64 MiB 150 vs 284, 1 GiB
// 1777 vs 1912 (host path 14, 41, 140, 1703). Smaller slots lose at 1 GiB (256
// KiB 2068, 128 KiB 2263), 64 channels lose from 32 MiB up (1 GiB 3226), and 256
// channels of 128 KiB lose from 64 MiB up (1 GiB 2954).
static constexpr int    kBroadcastFlowFifoSlots         = 8;  // == ncclFlowFifoSlots
static constexpr int    kBroadcastFlowCtasDefault       = 128;
static constexpr int    kBroadcastFlowCtasMax           = 256;
static constexpr size_t kBroadcastFlowChunkBytesDefault = 512 * 1024;
static constexpr size_t kBroadcastFlowChunkBytesMin     = 4 * 1024;
static constexpr size_t kBroadcastFlowChunkBytesMax     = 1024 * 1024;

// Whether the requirements provision the flow-ring FIFO (ctas * 8 * slot bytes
// per rank): only when the tier is enabled and could engage, i.e. one LSA team
// covers the world, the same condition bcastUseFlow checks per launch.
inline bool bcastFlowProvision(size_t flowMin, int nRanks, int nLsaTeams) {
  return flowMin != 0 && flowMin != kThresholdUnset && nRanks >= 2 && nLsaTeams == 1;
}

GIN_SDMA_HD inline bool bcastUseFlow(size_t msgBytes, int nRanks, int lsaSize, size_t flowMin) {
  return flowMin != 0 && flowMin != kThresholdUnset && nRanks >= 2 && lsaSize == nRanks &&
         msgBytes >= flowMin;
}

// Channel (CTA) count; NCCL_GIN_ANVIL_BCAST_FLOW_CTAS, unset or 0 for the default.
inline int bcastFlowCtas(size_t envCtas) {
  if (envCtas == kThresholdUnset || envCtas == 0) return kBroadcastFlowCtasDefault;
  return envCtas > (size_t)kBroadcastFlowCtasMax ? kBroadcastFlowCtasMax : (int)envCtas;
}

// FIFO slot bytes, the most one channel moves per Flow step.
// NCCL_GIN_ANVIL_BCAST_FLOW_CHUNK_BYTES, unset or 0 for the default; clamped and
// rounded down to 16 bytes so every chunk starts b128-aligned.
inline size_t bcastFlowChunkBytes(size_t envBytes) {
  size_t b = (envBytes == kThresholdUnset || envBytes == 0) ? kBroadcastFlowChunkBytesDefault : envBytes;
  if (b < kBroadcastFlowChunkBytesMin) b = kBroadcastFlowChunkBytesMin;
  if (b > kBroadcastFlowChunkBytesMax) b = kBroadcastFlowChunkBytesMax;
  return b & ~(size_t)15;
}

// Bytes one channel moves per Flow step for a msgBytes launch. Chunks go to the
// channels round-robin, so slot-sized steps leave channels idle once msgBytes is
// below ctas * slotBytes (16 MiB over 128 channels with 512 KiB slots keeps 32
// busy). The step is the message split evenly over the channels, rounded up to
// 16 bytes so every chunk starts b128-aligned, within [chunk min, slotBytes].
// Splitting further only adds per-step cost: 2 or 4 steps per channel were
// slower than 1 at every size from 1 MiB to 1 GiB (4x MI455X, December 2026).
// slotBytes comes from bcastFlowChunkBytes, so the result is 16-byte aligned.
GIN_SDMA_HD inline size_t bcastFlowStepBytes(size_t msgBytes, int ctas, size_t slotBytes) {
  if (ctas < 1) ctas = 1;
  size_t s = (msgBytes + (size_t)ctas - 1) / (size_t)ctas;
  s = (s + 15) & ~(size_t)15;
  if (s < kBroadcastFlowChunkBytesMin) s = kBroadcastFlowChunkBytesMin;
  if (s > slotBytes) s = slotBytes;
  return s;
}

enum class BcastLargeTier { None, Ring, ScatterAG, FlowRing };

// Which large tier the host dispatch selects, as one decision rather than two
// independent predicates. Under the shipped defaults (ring 32 MiB, SAG 2 MiB)
// BOTH predicates are true for every message at or above the ring cutover, so the
// tier that runs is fixed by this precedence -- ring first -- and nothing else.
// Asserting the predicates one at a time is satisfied by "both true" and would
// not catch the order being swapped; asserting this enum across the 1 MiB, 2 MiB
// and 32 MiB boundaries does.
//
// The precedence is what makes lsaSize load-bearing here. Ring is checked first,
// so on a world the LSA team does not cover, an lsaSize-blind gate would hand
// every message at or above the ring cutover to a tier that cannot reach an
// off-team peer, even though SAG sitting right behind it is network-capable.
// Refusing the ring on that topology is what lets the fall-through pick SAG.
//
// FlowRing is opt-in and, when enabled, outranks both: it exists to be compared
// against them. flowMin defaults to off so callers that predate it are unchanged.
GIN_SDMA_HD inline BcastLargeTier bcastLargeTier(size_t msgBytes, size_t count,
                                                 int nRanks, int lsaSize,
                                                 size_t ringMin, size_t sagMin,
                                                 size_t flowMin = kThresholdUnset) {
  if (bcastUseFlow(msgBytes, nRanks, lsaSize, flowMin)) return BcastLargeTier::FlowRing;
  if (bcastUseRing(msgBytes, count, nRanks, lsaSize, ringMin)) return BcastLargeTier::Ring;
  if (bcastUseScatterAllgather(msgBytes, count, nRanks, sagMin)) return BcastLargeTier::ScatterAG;
  return BcastLargeTier::None;
}

// Ring cutover when NCCL_GIN_ANVIL_BCAST_RING_MIN_BYTES is unset. gfx1250 defaults
// to 0 (ring off, so large messages take SAG): the ring relies on direct peer
// stores and a per-step barrier over the whole LSA team, and on MI450 that team
// spans every GPU of a fabric pod. Measured float, out-of-place, ring vs SAG with
// the gfx1250 SAG grid: 4x MI455X 32 MiB 1442 vs 190 us, 512 MiB 8576 vs 1768 us
// (no ring CTA, chunk or store-mode setting closes the gap); 2 and 4 hosts of an
// MI450 pod, ring 15-25x slower than the host path from 32 MiB to 512 MiB.
inline size_t bcastArchRingMinDefault(const char* gcnArchName) {
  return gcnArchMatches(gcnArchName, "gfx1250") ? 0 : kBroadcastRingMinDefault;
}

// Ring pipeline depth (chunks per CTA stripe). Env override (envChunks) wins when
// set (clamped to <= max); otherwise size-adaptive: target ~64 KiB per chunk of
// THIS CTA's stripe (msgBytes/ctas), clamped to [min,max]. Per-CTA sizing keeps
// the chunk bytes constant across sizes so small messages are not over-chunked.
// The kernel further clamps to <= sCount so none is empty.
GIN_SDMA_HD inline int bcastRingChunks(size_t msgBytes, int ctas, size_t envChunks) {
  if (envChunks != kThresholdUnset && envChunks > 0) {
    return (envChunks > (size_t)kBroadcastRingMaxChunks)
               ? kBroadcastRingMaxChunks : (int)envChunks;
  }
  if (ctas < 1) ctas = 1;
  size_t stripeBytes = msgBytes / (size_t)ctas;
  size_t c = stripeBytes / kBroadcastRingTargetChunk;
  if (c < (size_t)kBroadcastRingMinChunks) c = (size_t)kBroadcastRingMinChunks;
  if (c > (size_t)kBroadcastRingMaxChunks) c = (size_t)kBroadcastRingMaxChunks;
  return (int)c;
}

// In-kernel LL eligibility (inside the msgBytes<=sdmaThreshold branch):
// LL configured, 8-byte aligned, within the compile ceiling, and it fits the
// pre-sized slot count (a broadcast receiver needs msgBytes/8 u64 slots).
GIN_SDMA_HD inline bool bcastLLEligible(size_t msgBytes, int llSlots,
                                        size_t llMaxBytes) {
  return llSlots != 0 && (msgBytes % 8 == 0) && msgBytes <= llMaxBytes &&
         (msgBytes / 8) <= (size_t)llSlots;
}

enum class BcastTier { LL, LSADirect, Flat };

// Tier chosen by GinHybridBroadcastKernel (assumes the host already decided this
// is NOT the scatter+allgather / ring tier). Uses bcastLLEligible so the kernel
// and the tests share the decision.
GIN_SDMA_HD inline BcastTier bcastKernelTier(size_t msgBytes, size_t sdmaThreshold,
                                             int llSlots, size_t llMaxBytes) {
  if (msgBytes <= sdmaThreshold) {
    if (bcastLLEligible(msgBytes, llSlots, llMaxBytes)) return BcastTier::LL;
    return BcastTier::LSADirect;
  }
  return BcastTier::Flat;
}

// Sentinel meaning "CTA-count env var unset/empty/unparseable"; bcastHybridCtas() /
// bcastSagCtas() fall back to the size-adaptive ladder when the env value is this.
static constexpr size_t kBroadcastCtasUnset = (size_t)-1;

// Broadcast -D 3 size-adaptive CTA count (decoupled from -V, like AllGather). Keyed
// off the SAME tier predicates the kernels evaluate:
//   * LL tier (tiny, eligible): 1 CTA (kernel returns early for blockIdx.x != 0).
//   * LSA-direct tier (msg <= threshold, or SAG slice <= threshold): ~16 CTAs.
//   * GIN-put / Anvil-SDMA tier: few (4) CTAs -- only nRanks threads issue puts.
// NCCL_GIN_ANVIL_BCAST_CTAS pins a fixed count (diagnostic), clamped to the pool.
static constexpr int kBroadcastCtasLsa  = 16;
static constexpr int kBroadcastCtasSdma = 4;
static constexpr int kBroadcastCtasLL   = 1;

GIN_SDMA_HD inline int bcastHybridMaxCtas() {
  return (kBroadcastCtasLsa > kBroadcastCtasSdma) ? kBroadcastCtasLsa : kBroadcastCtasSdma;
}

// Barrier/lsaBarrier/signal pool for the hybrid + SAG kernels: max(-V, ladder peak).
GIN_SDMA_HD inline int bcastHybridPoolCtas(int deviceCtaCount) {
  const int maxTier = bcastHybridMaxCtas();
  return (deviceCtaCount > maxTier) ? deviceCtaCount : maxTier;
}

// Full pool covering the hybrid/SAG grids AND the ring's independent CTA count.
GIN_SDMA_HD inline int bcastPoolCtas(int deviceCtaCount, int ringCtasPeak) {
  int pool = bcastHybridPoolCtas(deviceCtaCount);
  return (ringCtasPeak > pool) ? ringCtasPeak : pool;
}

// Tier predicate for the flat hybrid kernel and SAG slice sizing.
GIN_SDMA_HD inline bool bcastChunkUsesLsaTier(size_t msgBytes, size_t sdmaThreshold) {
  return msgBytes <= sdmaThreshold;
}

// Launched grid for GinHybridBroadcastKernel (-D 3 flat/LL/LSA path).
GIN_SDMA_HD inline int bcastHybridCtas(size_t msgBytes, size_t sdmaThreshold,
                                       int llSlots, size_t llMaxBytes,
                                       size_t envCtas, int poolCtas) {
  if (poolCtas < 1) poolCtas = 1;
  if (envCtas != kBroadcastCtasUnset && envCtas > 0)
    return (envCtas > (size_t)poolCtas) ? poolCtas : (int)envCtas;
  if (msgBytes <= sdmaThreshold) {
    if (bcastLLEligible(msgBytes, llSlots, llMaxBytes))
      return kBroadcastCtasLL;
    const int adaptive = kBroadcastCtasLsa;
    return (adaptive > poolCtas) ? poolCtas : adaptive;
  }
  const int adaptive = kBroadcastCtasSdma;
  return (adaptive > poolCtas) ? poolCtas : adaptive;
}

// Launched grid for GinScatterAllgatherBroadcastKernel. Keys off the per-rank
// allgather slice (msgBytes / nRanks), matching the AllGather adaptive ladder;
// sdmaCtas is the grid once the slice takes the GIN tier (bcastArchSagSdmaCtas).
GIN_SDMA_HD inline int bcastSagCtas(size_t msgBytes, int nRanks, size_t sdmaThreshold,
                                    size_t envCtas, int poolCtas,
                                    int sdmaCtas = kBroadcastCtasSdma) {
  if (poolCtas < 1) poolCtas = 1;
  if (envCtas != kBroadcastCtasUnset && envCtas > 0)
    return (envCtas > (size_t)poolCtas) ? poolCtas : (int)envCtas;
  size_t sliceBytes = (nRanks > 0) ? (msgBytes / (size_t)nRanks) : msgBytes;
  const int adaptive = bcastChunkUsesLsaTier(sliceBytes, sdmaThreshold)
                           ? kBroadcastCtasLsa : (sdmaCtas < 1 ? 1 : sdmaCtas);
  return (adaptive > poolCtas) ? poolCtas : adaptive;
}

// SAG grid for a GIN-tier slice. Block 0 issues every put, so the other CTAs only
// share the root's out-of-place copy of its own slice, and in-place is unaffected.
// On 4x MI455X (gfx1250) that copy dominates: out-of-place float 512 MiB takes
// 3002 us with 4 CTAs, 2184 with 8 and 1768 with 16 (host path 2042).
inline int bcastArchSagSdmaCtas(const char* gcnArchName) {
  return gcnArchMatches(gcnArchName, "gfx1250") ? kBroadcastCtasLsa : kBroadcastCtasSdma;
}

// ginSignalCount for Broadcast case 3: >=2 so the SAG two-signal scheme works.
GIN_SDMA_HD inline int bcastSignalCount(int deviceCtaCount) {
  return (deviceCtaCount < 2) ? 2 : deviceCtaCount;
}

// Even split with the remainder folded into the last rank's slice (SAG / ring).
struct Chunk {
  size_t count;      // elements in this rank's slice
  size_t eltOffset;  // element offset of this rank's slice
};
GIN_SDMA_HD inline Chunk sagChunk(size_t totalCount, int nRanks, int rank) {
  Chunk c{0, 0};
  if (nRanks <= 0) return c;
  size_t base = totalCount / (size_t)nRanks;
  size_t tail = totalCount - base * (size_t)(nRanks - 1);
  c.count = (rank == nRanks - 1) ? tail : base;
  c.eltOffset = (size_t)rank * base;
  return c;
}

// ----------------------- pipelined scatter+allgather -----------------------
// The SAG kernel above sends about 2(N-1)/N of the message out of the root (its
// scatter, then its own slice again in the allgather) and runs the two phases
// back to back, so it takes about 2M/B where B is a GPU's SDMA egress. The
// pipelined variant gives the root no slice: the message is cut into K chunks,
// each chunk into N-1 pieces owned by the non-root ranks. The root puts piece o of
// every chunk to owner o, and each owner forwards a piece to every other rank as
// soon as it lands, so chunk k's allgather overlaps chunk k+1's scatter. Every GPU
// then sends and receives about M (the root's out-of-place recvbuff is filled by
// the owners' forwards), which bounds the time near M/B plus one chunk of fill.
// Measured on an MI450 pod: B is about 760 GB/s whether the root feeds 3, 7 or 15
// peers, and one SDMA queue moves about 254 GB/s.
//
// Chunks stay large because each one is a dependent SDMA step. On the pod, posting
// one put takes the issuing thread about 8 us whatever its size, and a weak signal
// then waits for the copy before its atomic, so a step costs 25-40 us. With more
// ranks than SDMA engines peers share queues, which makes small chunks worse still.

// Pieces are whole multiples of this many bytes (bar the message tail), so no put
// starts mid-page.
static constexpr size_t kBroadcastSagPipeAlignBytes = 4096;
// Default bytes per chunk (the whole chunk, split over the N-1 owners).
static constexpr size_t kBroadcastSagPipeChunkBytes = 128ull * 1024 * 1024;  // 128 MiB
// Worlds up to this size start pipelining at one chunk's worth of message and may
// use up to kBroadcastSagPipeMaxChunksSmall chunks; larger worlds start at two
// chunks' worth and stop at kBroadcastSagPipeMaxChunksLarge.
static constexpr int    kBroadcastSagPipeSmallWorld     = 8;
static constexpr int    kBroadcastSagPipeMaxChunksSmall = 8;
static constexpr int    kBroadcastSagPipeMaxChunksLarge = 4;
// Clamp for NCCL_GIN_ANVIL_BCAST_SAG_CHUNKS.
static constexpr int    kBroadcastSagPipeMaxChunks      = 64;

// Default chunk count, 0 meaning the unpipelined SAG kernel. Fitted on an MI450 pod
// (1 to 8 hosts of 4 GPUs, float, in and out of place): from those sizes on, two
// chunks beat or match the unpipelined kernel at every host count, and more chunks
// only pay off at 512 MiB and above.
GIN_SDMA_HD inline int bcastSagPipeChunksDefault(size_t msgBytes, int nRanks) {
  const bool small = nRanks <= kBroadcastSagPipeSmallWorld;
  const size_t minBytes = small ? kBroadcastSagPipeChunkBytes : 2 * kBroadcastSagPipeChunkBytes;
  if (msgBytes < minBytes) return 0;
  const size_t maxChunks = (size_t)(small ? kBroadcastSagPipeMaxChunksSmall : kBroadcastSagPipeMaxChunksLarge);
  size_t c = msgBytes / kBroadcastSagPipeChunkBytes;
  if (c < 2) c = 2;
  if (c > maxChunks) c = maxChunks;
  return (int)c;
}

// SAG pipeline chunk count, 0 meaning the unpipelined kernel. envChunks
// (NCCL_GIN_ANVIL_BCAST_SAG_CHUNKS) wins when set, clamped to the max; otherwise
// the default applies where the arch pipelines (bcastArchSagPipelined). The count
// is then cut so each of the K*(N-1) pieces gets at least one alignment unit: the
// kernel puts every piece and counts one signal per put, so none may be empty.
GIN_SDMA_HD inline int bcastSagPipeChunks(size_t msgBytes, int nRanks, size_t envChunks, bool archPipelined) {
  if (nRanks < 2) return 0;
  size_t c;
  if (envChunks != kThresholdUnset) {
    c = (envChunks > (size_t)kBroadcastSagPipeMaxChunks) ? (size_t)kBroadcastSagPipeMaxChunks : envChunks;
  } else {
    c = archPipelined ? (size_t)bcastSagPipeChunksDefault(msgBytes, nRanks) : 0;
  }
  const size_t nUnits = (msgBytes + kBroadcastSagPipeAlignBytes - 1) / kBroadcastSagPipeAlignBytes;
  const size_t maxByUnits = nUnits / (size_t)(nRanks - 1);
  return (int)(c < maxByUnits ? c : maxByUnits);
}

// Owner index of `rank` in the pipelined SAG: ranks after the root in ring order
// own pieces 0..N-2; the root owns none and gets -1.
GIN_SDMA_HD inline int bcastSagPipeOwner(int rank, int root, int nRanks) {
  if (nRanks <= 0 || rank == root) return -1;
  return ((rank - root - 1) % nRanks + nRanks) % nRanks;
}

// Piece owned by owner o in chunk k: piece p = k*nOwners + o of K*nOwners pieces
// tiling [0,count) in order. Boundaries fall on multiples of `unit` elements (the
// alignment in elements), so pieces differ by at most one unit and only the last
// can end mid-unit. Pieces are empty when count has fewer units than pieces.
GIN_SDMA_HD inline Chunk bcastSagPipePiece(size_t count, size_t unit, int K, int nOwners, int k, int o) {
  Chunk c{0, 0};
  if (K <= 0 || nOwners <= 0 || k < 0 || k >= K || o < 0 || o >= nOwners) return c;
  if (unit == 0) unit = 1;
  const size_t P = (size_t)K * (size_t)nOwners;
  const size_t p = (size_t)k * (size_t)nOwners + (size_t)o;
  const size_t nUnits = (count + unit - 1) / unit;
  size_t s = nUnits * p / P * unit;
  size_t e = nUnits * (p + 1) / P * unit;
  if (s > count) s = count;
  if (e > count) e = count;
  c.eltOffset = s;
  c.count = e - s;
  return c;
}

// Whether SAG runs pipelined when NCCL_GIN_ANVIL_BCAST_SAG_CHUNKS is unset. On by
// default on gfx1250, where it was measured; elsewhere the original kernel stays.
inline bool bcastArchSagPipelined(const char* gcnArchName) {
  return gcnArchMatches(gcnArchName, "gfx1250");
}

// ------------------------------ ring tiling ------------------------------
// The default large tier is the SM ring, and its two-level split -- a CTA stripe
// of the buffer, then a pipeline chunk of that stripe -- used to be open-coded at
// every kernel that walks it. It lives here so the tiling that actually ships is
// the tiling the host tests assert (sagChunk, which the tests did cover, is used
// only by the scatter+allgather tier).

// CTA stripe: block b owns [ (count*b)/nBlocks, (count*(b+1))/nBlocks ). Balanced
// to within one element and, by construction, a partition of [0,count).
GIN_SDMA_HD inline Chunk ringStripe(size_t count, int block, int nBlocks) {
  Chunk c{0, 0};
  if (nBlocks <= 0 || block < 0 || block >= nBlocks) return c;
  const size_t base = (count * (size_t)block) / (size_t)nBlocks;
  const size_t end = (count * (size_t)(block + 1)) / (size_t)nBlocks;
  c.eltOffset = base;
  c.count = end - base;
  return c;
}

// Pipeline chunk c of C within a stripe: the same balanced split applied again,
// offset to the stripe base. Partitions the stripe for c in [0,C).
GIN_SDMA_HD inline Chunk ringChunk(size_t stripeBase, size_t stripeCount, int c, int C) {
  Chunk k{0, 0};
  if (C <= 0 || c < 0 || c >= C) return k;
  const size_t s = (stripeCount * (size_t)c) / (size_t)C;
  const size_t e = (stripeCount * (size_t)(c + 1)) / (size_t)C;
  k.eltOffset = stripeBase + s;
  k.count = e - s;
  return k;
}

}  // namespace gin_sdma

#endif  // GIN_SDMA_BROADCAST_POLICY_H_
