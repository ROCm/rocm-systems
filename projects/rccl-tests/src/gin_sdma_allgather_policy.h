/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Pure, host-testable policy helpers for the GIN Anvil-SDMA hybrid AllGather
// (all_gather_perf -D 3, GinHybridAllGatherKernel). These capture the message
// sizing, tier-selection, threshold-resolution and bandwidth math that the
// device kernel and rccl-tests host scaffolding both rely on, in one place that
// can be unit-tested on the host with no GPU (see gin_sdma_allgather_policy_test.cpp).
//
// The device kernel calls the same helpers so the LSA<->SDMA crossover predicate
// tested on the host is byte-for-byte the one that runs on the GPU. Under
// GIN_SDMA_HOST_ONLY the __host__/__device__ attributes drop to no-ops so the
// header compiles as plain C++ for the host unit test.

#ifndef GIN_SDMA_ALLGATHER_POLICY_H_
#define GIN_SDMA_ALLGATHER_POLICY_H_

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "gin_sdma_broadcast_policy.h"

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#include <cstdlib>
#endif

#if defined(GIN_SDMA_HOST_ONLY)
#ifndef GIN_SDMA_AG_HD
#define GIN_SDMA_AG_HD /* host-only: no HIP attributes */
#endif
#else
#include <hip/hip_runtime.h>
#ifndef GIN_SDMA_AG_HD
#define GIN_SDMA_AG_HD __host__ __device__
#endif
#endif

namespace gin_sdma_allgather {

// Per-rank send element count used by all_gather_perf: floor(count/nranks)
// rounded down to a 16-byte-aligned element count (16/eltSize elements). eltSize
// must be a power-of-two divisor of 16 (1,2,4,8,16), matching wordSize() of the
// rccl-tests element types. Returns 0 if inputs are degenerate.
GIN_SDMA_AG_HD inline size_t chunkBaseCount(size_t count, size_t eltSize, int nranks) {
  if (nranks <= 0 || eltSize == 0 || eltSize > 16) return 0;
  const size_t perRank = count / (size_t)nranks;
  const size_t eltsPer16 = 16 / eltSize;   // 16,8,4,2,1
  const size_t mask = ~(eltsPer16 - 1);    // align down to a multiple of eltsPer16
  return perRank & mask;
}

// Per-rank send bytes for the AllGather (== the GinHybridAllGatherKernel chunk).
GIN_SDMA_AG_HD inline size_t chunkBytes(size_t perRankCount, size_t eltSize) {
  return perRankCount * eltSize;
}

// Tier predicate driving GinHybridAllGatherKernel: a per-rank chunk at or below
// the threshold takes the direct-LSA all-peers store tier; above it takes the
// all-peers GIN-put (Anvil-SDMA) tier. This is THE crossover the device kernel
// evaluates (chunkBytes <= sdmaThreshold).
GIN_SDMA_AG_HD inline bool chunkUsesLsaTier(size_t chunkBytes_, size_t sdmaThreshold) {
  return chunkBytes_ <= sdmaThreshold;
}

// Compiled default AllGather LSA<->SDMA crossover (bytes per rank). 32 KiB is the
// measured crossover on 8x MI355X (gfx950): LSA-direct xGMI stores win at/below
// it (plateau ~6.3 GB/s), Anvil-SDMA copy engines win above it (scale to
// ~390 GB/s). Used when neither the per-collective nor the global env override
// is set. Decoupled from the backend gin.put inline threshold
// (NCCL_GIN_ANVIL_SDMA_THRESHOLD / ctx->sdmaThreshold), which stays global.
static constexpr size_t kAllGatherSdmaThresholdDefault = 32768;

// Env knobs of the AllGather and Gather -D 3 paths.
static constexpr const char* kSdmaThresholdEnv = "NCCL_GIN_ANVIL_SDMA_THRESHOLD";
static constexpr const char* kAllGatherSdmaThresholdEnv = "NCCL_GIN_ANVIL_SDMA_THRESHOLD_ALLGATHER";
static constexpr const char* kGatherSdmaThresholdEnv = "NCCL_GIN_ANVIL_SDMA_THRESHOLD_GATHER";
static constexpr const char* kAllGatherCtasEnv = "NCCL_GIN_ANVIL_SDMA_ALLGATHER_CTAS";
static constexpr const char* kAllGatherCtasEnvAlias = "NCCL_GIN_ANVIL_AG_CTAS";  // deprecated
static constexpr const char* kGatherCtasEnv = "NCCL_GIN_ANVIL_SDMA_GATHER_CTAS";

// Measured LSA<->SDMA crossover for one GPU architecture, keyed by the base name
// of hipDeviceProp_t::gcnArchName (e.g. "gfx942").
struct ArchSdmaThreshold {
  const char* arch;
  size_t threshold;
};

// The compiled default for the device's architecture: the first table entry whose
// arch matches gcnArchName up to its end or a feature/variant suffix (':' or '-'),
// so "gfx1250" matches "gfx1250-strict" and "gfx942" matches "gfx942:sramecc+:xnack-",
// but "gfx94" matches neither. Falls back when the name is null or not in the table.
inline bool gcnArchMatches(const char* gcnArchName, const char* arch) {
  if (!gcnArchName || !arch) return false;
  const char* a = arch;
  const char* g = gcnArchName;
  while (*a && *a == *g) { a++; g++; }
  return *a == '\0' && (*g == '\0' || *g == ':' || *g == '-');
}

inline size_t archSdmaThreshold(const char* gcnArchName, const ArchSdmaThreshold* table,
                                size_t tableSize, size_t fallback) {
  if (!gcnArchName || !table) return fallback;
  for (size_t i = 0; i < tableSize; i++) {
    if (gcnArchMatches(gcnArchName, table[i].arch)) return table[i].threshold;
  }
  return fallback;
}

// Sentinel meaning "CTA-count env var unset/empty/unparseable"; allGatherCtas()
// falls back to the size-adaptive ladder when the env value is this sentinel.
static constexpr size_t kAllGatherCtasUnset = (size_t)-1;

// CTA budget of every -D 3 AllGather launch: NCCL_GIN_ANVIL_ALLGATHER_MAX_CTAS, unset or 0
// for none. It lowers the grid of every tier (LL, LSA, GIN puts, LL128) and any per-tier
// pin above it, never raises one, and leaves the tier choice unchanged. Every tier is
// correct on any grid of at least one CTA; fewer CTAs only move less data in parallel.
static constexpr const char* kAllGatherMaxCtasEnv = "NCCL_GIN_ANVIL_ALLGATHER_MAX_CTAS";

// The lower of two CTA limits, each kAllGatherCtasUnset or 0 when absent; absent if both are.
GIN_SDMA_AG_HD inline size_t allGatherMinCtas(size_t a, size_t b) {
  const bool hasA = a != kAllGatherCtasUnset && a > 0;
  const bool hasB = b != kAllGatherCtasUnset && b > 0;
  if (!hasA) return hasB ? b : kAllGatherCtasUnset;
  return hasB && b < a ? b : a;
}

// AllGather -D 3 size-adaptive CTA count (decoupled from -V, like the
// broadcast/reduce rings). Keyed off the SAME tier predicate the kernel
// evaluates (chunkUsesLsaTier), so the CTA choice tracks the actual tier even when
// NCCL_GIN_ANVIL_SDMA_THRESHOLD[_ALLGATHER] moves the crossover:
//   * LSA-direct tier (chunk <= threshold): a grid-stride all-peers store that
//     scales with threads; ~16 CTAs peaks on 8x MI355X (128 KiB 448% of 1-CTA;
//     tiny sizes are latency-bound and CTA-indifferent).
//   * GIN-put / Anvil-SDMA tier (chunk > threshold): peers are partitioned across
//     CTAs (peer p -> CTA p % gridDim.x); only the receiving CTA waits on its
//     signal. Four CTAs give one put slot per peer on 8-rank MI355X; extra CTAs
//     beyond nRanks are unused for puts.
// NCCL_GIN_ANVIL_SDMA_ALLGATHER_CTAS pins a fixed count for all sizes (diagnostic).
// NCCL_GIN_ANVIL_AG_CTAS is a deprecated alias. The pin is
// clamped to the launched barrier/lsaBarrier/signal pool (allGatherPoolCtas): the
// kernel indexes those pools by blockIdx.x, so a pin above the pool would launch
// more CTAs than slots and read/write past the arrays. See allGatherCtas().
static constexpr int kAllGatherCtasLsa  = 16;   // chunk <= threshold (direct store)
static constexpr int kAllGatherCtasSdma = 4;    // chunk >  threshold (GIN puts)
GIN_SDMA_AG_HD inline int allGatherMaxCtas() {
  return (kAllGatherCtasLsa > kAllGatherCtasSdma) ? kAllGatherCtasLsa : kAllGatherCtasSdma;
}

// Size of the barrier/lsaBarrier/signal pools the AllGather kernel launches with:
// max(-V/deviceCtaCount, the size-adaptive ladder's peak). This is BOTH the pool
// allocated in AllGatherGetDevCommRequirements AND the ceiling that allGatherCtas()
// clamps any launched grid to, so the "grid <= pool" invariant lives in one place.
GIN_SDMA_AG_HD inline int allGatherPoolCtas(int deviceCtaCount) {
  const int maxTier = allGatherMaxCtas();
  return (deviceCtaCount > maxTier) ? deviceCtaCount : maxTier;
}

// Launched grid CTA count. With no env pin, the size-adaptive ladder (kAllGatherCtasLsa
// / kAllGatherCtasSdma, both <= poolCtas) is used. An NCCL_GIN_ANVIL_SDMA_ALLGATHER_CTAS
// pin is
// honored but clamped to poolCtas so the grid never exceeds the barrier/signal pool
// (avoids the OOB the pin used to allow when it exceeded max(-V, 16)).
// sdmaCtas is the SDMA-tier grid; Gather passes 1 because it issues a single put.
// lsaCtas is the LSA-tier grid; Gather passes its per-size ladder (lsaCtasFromLadder).
GIN_SDMA_AG_HD inline int allGatherCtas(size_t chunkBytes_, size_t sdmaThreshold,
                                        size_t envCtas, int poolCtas,
                                        int sdmaCtas = kAllGatherCtasSdma,
                                        int lsaCtas = kAllGatherCtasLsa) {
  if (poolCtas < 1) poolCtas = 1;
  if (envCtas != kAllGatherCtasUnset && envCtas > 0)
    return (envCtas > (size_t)poolCtas) ? poolCtas : (int)envCtas;
  int adaptive = chunkUsesLsaTier(chunkBytes_, sdmaThreshold) ? lsaCtas : sdmaCtas;
  if (adaptive < 1) adaptive = 1;
  return (adaptive > poolCtas) ? poolCtas : adaptive;
}

// LL tier: each rank stores its chunk as epoch-tagged 16-byte lines (8 data bytes) into
// every peer's LL buffer, then copies the lines in its own buffer into its recvbuff. A
// line's data lands with its tag, so there are no barriers. The two epoch-parity slot
// sets need no credits: every rank receives from every peer before its next epoch.
//
// Per-rank cap: NCCL_GIN_ANVIL_ALLGATHER_LL_MAX_BYTES (0 disables), else
// kAllGatherLLMaxBytesByArch (0 where unmeasured), at most kAllGatherLLMaxBytes. Chunks
// up to the cap take LL even above the LSA<->SDMA threshold; a threshold of 0 still
// forces SDMA. The buffer holds kAllGatherLLPacksPerEpoch packs per rank per CTA per
// epoch, for kAllGatherCtasLLMax CTAs.
static constexpr size_t kAllGatherLLMaxBytes = 64u << 10;
static constexpr const char* kAllGatherLLMaxBytesEnv = "NCCL_GIN_ANVIL_ALLGATHER_LL_MAX_BYTES";
static constexpr int kAllGatherLLThreads = 512;
static constexpr int kAllGatherCtasLLMax = 64;
// Most packs per rank each LL CTA moves. A CTA's remote-store rate bounds LL, so the
// grid grows with the chunk.
static constexpr int kAllGatherLLPacksPerCta = 64;
// Lines each LL CTA broadcasts (its packs times the LSA ranks) in the default grid, so
// the packs per CTA shrink as the ranks grow.
static constexpr int kAllGatherLLLinesPerCta = 128;
// Chunks of at most this many packs run on one CTA whatever the ranks.
static constexpr int kAllGatherLLOneCtaPacks = 32;
// Most packs per rank one CTA moves per epoch, sized for the default grid at the cap. A
// pin to fewer CTAs runs more epochs per launch.
static constexpr int kAllGatherLLPacksPerEpoch = 128;
static_assert(kAllGatherLLPacksPerEpoch <= kAllGatherLLThreads, "one bcast pack per thread");
static_assert((int)(kAllGatherLLMaxBytes / 8) <= kAllGatherLLPacksPerEpoch * kAllGatherCtasLLMax,
              "the default grid at the cap needs one epoch");

// LL beats both other tiers up to 64 KiB per rank on 4x and 8x MI455X (gfx1250).
static constexpr ArchSdmaThreshold kAllGatherLLMaxBytesByArch[] = {
  {"gfx1250", 64u << 10},
};

inline size_t allGatherArchLLMaxBytes(const char* gcnArchName) {
  return archSdmaThreshold(gcnArchName, kAllGatherLLMaxBytesByArch,
                           sizeof(kAllGatherLLMaxBytesByArch) / sizeof(kAllGatherLLMaxBytesByArch[0]), 0);
}

// With the LL128 tier on, LL keeps at most this many bytes gathered, and only up to
// kAllGatherLLMaxRanksWithLL128 ranks; above those LL128 is as fast or faster.
static constexpr size_t kAllGatherLLMaxGatherBytesWithLL128 = 128u << 10;
static constexpr int kAllGatherLLMaxRanksWithLL128 = 8;

// Default LL cap for lsaRanks ranks: the arch default, or with LL128 on the share of
// kAllGatherLLMaxGatherBytesWithLL128 and 0 above kAllGatherLLMaxRanksWithLL128 ranks.
inline size_t allGatherLLRankCap(size_t archMaxBytes, int lsaRanks, bool withLL128) {
  if (!withLL128 || lsaRanks < 1) return archMaxBytes;
  if (lsaRanks > kAllGatherLLMaxRanksWithLL128) return 0;
  const size_t byRanks = kAllGatherLLMaxGatherBytesWithLL128 / (size_t)lsaRanks / 8 * 8;
  return byRanks < archMaxBytes ? byRanks : archMaxBytes;
}

// LL cap given the agreed LL128 cap: the cap with LL128 on (withLL128MaxBytes) only when
// LL128 takes every size LL gives up, up to the cap without it (withoutMaxBytes); else
// the cap without it, so no size LL gives up falls through to the LSA or GIN-put tier.
GIN_SDMA_AG_HD inline size_t allGatherLLCapWithLL128(size_t withoutMaxBytes, size_t withLL128MaxBytes,
                                                     size_t ll128MaxBytes) {
  return ll128MaxBytes >= withoutMaxBytes ? withLL128MaxBytes : withoutMaxBytes;
}

// LL128 tier, above the LL cap: every rank pushes its chunk into a staging slot in
// every peer's devComm buffer as 128-byte lines of 120 data bytes and an epoch flag, and
// every rank unpacks its slots into its receive window. It uses the gfx1250 layout of
// RCCL's fabric LL128 (8 lanes store one line in a single cooperative atomic access), so
// it runs only on gfx1250 builds with those builtins. The flag travels with the data: no
// ready or done round trips.
//
// Per-rank chunk cap: NCCL_GIN_ANVIL_ALLGATHER_LL128_MAX_BYTES (0 disables), else the
// architecture default, clamped to kAllGatherLL128MaxBytes and rounded down to 16. The
// staging buffer holds two banks of one slot per rank sized for the cap
// (allGatherLL128BufferBytes).
static constexpr size_t kAllGatherLL128MaxBytes = 16u << 20;
static constexpr const char* kAllGatherLL128MaxBytesEnv = "NCCL_GIN_ANVIL_ALLGATHER_LL128_MAX_BYTES";
static constexpr size_t kAllGatherLL128AlignBytes = 16;
static constexpr int kAllGatherLL128Warp = 32;
static constexpr int kAllGatherLL128WordsPerThread = 8;
static constexpr size_t kAllGatherLL128WireBytesPerSlice = kAllGatherLL128Warp * kAllGatherLL128WordsPerThread * 8;
static constexpr size_t kAllGatherLL128DataBytesPerSlice = kAllGatherLL128WireBytesPerSlice / 128 * 120;
// Most CTAs one launch runs; also the epoch cells the staging buffer holds.
static constexpr int kAllGatherLL128CtasMax = 256;
static constexpr int kAllGatherLL128Threads = 256;
static constexpr const char* kAllGatherLL128CtasEnv = "NCCL_GIN_ANVIL_ALLGATHER_LL128_CTAS";
static constexpr const char* kAllGatherLL128ThreadsEnv = "NCCL_GIN_ANVIL_ALLGATHER_LL128_THREADS";

static constexpr ArchSdmaThreshold kAllGatherLL128MaxBytesByArch[] = {
  {"gfx1250", 8u << 20},
};

inline bool allGatherLL128ArchSupported(const char* gcnArchName) {
  return gcnArchMatches(gcnArchName, "gfx1250");
}

inline size_t allGatherArchLL128MaxBytes(const char* gcnArchName) {
  return archSdmaThreshold(gcnArchName, kAllGatherLL128MaxBytesByArch,
                           sizeof(kAllGatherLL128MaxBytesByArch) / sizeof(kAllGatherLL128MaxBytesByArch[0]), 0);
}

// Every peer's staging slot is reached through LSA.
GIN_SDMA_AG_HD inline bool allGatherLL128Capable(int nRanks, int lsaSize) {
  return nRanks >= 2 && lsaSize == nRanks;
}

// Slice layout: lane l puts register pair g at wire words g * 32 + 2 * l and + 1, so each
// 8-lane group fills one 128-byte line per pair, and the group's last lane carries the
// line's flag in its high word. That lane holds one 16-byte payload chunk per two pairs
// (the even pair's), every other lane one per pair: 120 chunks a slice.
GIN_SDMA_AG_HD inline bool allGatherLL128IsFlagLane(int lane) {
  return lane % 8 == 7;
}

// The payload chunk (16-byte index within the slice) register pair g of `lane` holds.
GIN_SDMA_AG_HD inline int allGatherLL128ChunkIx(int g, int lane) {
  return g * kAllGatherLL128Warp - 4 * (g / 2) + lane - (g % 2) * (lane / 8);
}

GIN_SDMA_AG_HD inline size_t allGatherLL128Slices(size_t bytes) {
  return (bytes + kAllGatherLL128DataBytesPerSlice - 1) / kAllGatherLL128DataBytesPerSlice;
}

// One sender's slot: whole slices for the cap.
GIN_SDMA_AG_HD inline size_t allGatherLL128SlotBytes(size_t maxBytes) {
  return allGatherLL128Slices(maxBytes) * kAllGatherLL128WireBytesPerSlice;
}

GIN_SDMA_AG_HD inline size_t allGatherLL128BankBytes(int nRanks, size_t maxBytes) {
  return (size_t)nRanks * allGatherLL128SlotBytes(maxBytes);
}

// Staging buffer: two banks, then one epoch cell per CTA.
GIN_SDMA_AG_HD inline size_t allGatherLL128BufferBytes(int nRanks, size_t maxBytes) {
  return 2 * allGatherLL128BankBytes(nRanks, maxBytes) + kAllGatherLL128CtasMax * sizeof(uint32_t);
}

struct AllGatherLL128Config {
  int peerCtas;
  int blocksPerPeer;
  int threads;
};

// One warp per slice of the chunk on peerCtas columns of blocksPerPeer CTAs, at most
// envCtas (default and ceiling kAllGatherLL128CtasMax) and the CTA budget maxCtas in all:
// one column per peer when the CTAs allow, else every column serves several peers.
// envThreads pins the block size, a multiple of the warp in [32, 1024].
GIN_SDMA_AG_HD inline AllGatherLL128Config allGatherLL128Config(int nRanks, size_t chunkBytes_,
                                                                size_t envCtas = kAllGatherCtasUnset,
                                                                size_t envThreads = kAllGatherCtasUnset,
                                                                size_t maxCtas = kAllGatherCtasUnset) {
  int threads = kAllGatherLL128Threads;
  if (envThreads != kAllGatherCtasUnset && envThreads > 0)
    threads = envThreads > 1024 ? 1024 : (int)envThreads;
  threads = threads < kAllGatherLL128Warp ? kAllGatherLL128Warp : threads / kAllGatherLL128Warp * kAllGatherLL128Warp;
  const size_t limit = allGatherMinCtas(envCtas, maxCtas);
  size_t ctas = kAllGatherLL128CtasMax;
  if (limit != kAllGatherCtasUnset && limit < ctas) ctas = limit;
  const int peers = nRanks > 1 ? nRanks - 1 : 1;
  const int peerCtas = ctas < (size_t)peers ? (int)ctas : peers;
  const size_t share = ctas / (size_t)peerCtas;
  const size_t warps = (size_t)(threads / kAllGatherLL128Warp);
  size_t bpp = (allGatherLL128Slices(chunkBytes_) + warps - 1) / warps;
  if (bpp > share) bpp = share;
  if (bpp < 1) bpp = 1;
  return AllGatherLL128Config{peerCtas, (int)bpp, threads};
}

enum class AllGatherTier { LL, LL128, Lsa, Sdma };

// The tier a -D 3 AllGather runs. llMaxBytes and ll128MaxBytes are the resolved LL and
// LL128 caps, or 0 when that tier's buffer is not provisioned. Every input is identical
// on all ranks, so all ranks pick the same tier.
GIN_SDMA_AG_HD inline AllGatherTier allGatherTier(size_t chunkBytes_, size_t sdmaThreshold,
                                                  size_t llMaxBytes, size_t sendOffset,
                                                  size_t recvOffset, size_t ll128MaxBytes = 0) {
  if (sdmaThreshold != 0 && chunkBytes_ > 0 && chunkBytes_ <= llMaxBytes && chunkBytes_ % 8 == 0 &&
      sendOffset % 8 == 0 && recvOffset % 8 == 0)
    return AllGatherTier::LL;
  if (sdmaThreshold != 0 && chunkBytes_ > 0 && chunkBytes_ <= ll128MaxBytes &&
      chunkBytes_ % kAllGatherLL128AlignBytes == 0 && sendOffset % kAllGatherLL128AlignBytes == 0 &&
      recvOffset % kAllGatherLL128AlignBytes == 0)
    return AllGatherTier::LL128;
  return chunkUsesLsaTier(chunkBytes_, sdmaThreshold) ? AllGatherTier::Lsa : AllGatherTier::Sdma;
}

// Packs per rank per CTA of the default LL grid: kAllGatherLLLinesPerCta / lsaRanks, in
// [1, kAllGatherLLPacksPerCta].
GIN_SDMA_AG_HD inline int allGatherLLPacksPerCta(int lsaRanks) {
  const int packs = lsaRanks > 0 ? kAllGatherLLLinesPerCta / lsaRanks : kAllGatherLLPacksPerCta;
  return packs < 1 ? 1 : (packs > kAllGatherLLPacksPerCta ? kAllGatherLLPacksPerCta : packs);
}

// LL grid: one CTA up to kAllGatherLLOneCtaPacks packs, else one CTA per
// allGatherLLPacksPerCta(lsaRanks) packs, at most kAllGatherCtasLLMax. A CTA-count pin
// is honored, clamped to the LL buffer's CTA count.
GIN_SDMA_AG_HD inline int allGatherLLCtas(size_t chunkBytes_, size_t envCtas, int lsaRanks) {
  if (envCtas != kAllGatherCtasUnset && envCtas > 0)
    return (envCtas > (size_t)kAllGatherCtasLLMax) ? kAllGatherCtasLLMax : (int)envCtas;
  const size_t packs = chunkBytes_ / 8;
  if (packs <= (size_t)kAllGatherLLOneCtaPacks) return 1;
  const size_t perCta = (size_t)allGatherLLPacksPerCta(lsaRanks);
  size_t ctas = (packs + perCta - 1) / perCta;
  if (ctas < 1) ctas = 1;
  return (ctas > (size_t)kAllGatherCtasLLMax) ? kAllGatherCtasLLMax : (int)ctas;
}

// Grid of an LL, LSA or GIN-put launch: allGatherLLCtas for the LL tier, else otherCtas
// (the LSA or GIN-put grid), lowered to the CTA budget maxCtas.
GIN_SDMA_AG_HD inline int allGatherLaunchCtas(AllGatherTier tier, size_t chunkBytes_, size_t envCtas,
                                              int lsaRanks, int otherCtas, size_t maxCtas) {
  const int ctas = tier == AllGatherTier::LL ? allGatherLLCtas(chunkBytes_, envCtas, lsaRanks) : otherCtas;
  return (int)allGatherMinCtas((size_t)ctas, maxCtas);
}

// LL slots per CTA: kAllGatherLLPacksPerEpoch 8-byte packs from each of nRanks ranks.
GIN_SDMA_AG_HD inline int allGatherLLSlots(int nRanks) {
  return nRanks * kAllGatherLLPacksPerEpoch;
}

// Packs per rank one CTA moves per epoch: the chunk split evenly over the grid, at most
// kAllGatherLLPacksPerEpoch.
GIN_SDMA_AG_HD inline int allGatherLLPacksPerEpoch(int nPacks, int gridCtas) {
  if (gridCtas < 1) gridCtas = 1;
  const int even = (nPacks + gridCtas - 1) / gridCtas;
  return even < kAllGatherLLPacksPerEpoch ? even : kAllGatherLLPacksPerEpoch;
}

// One step of an LSA-tier CTA ladder: chunks of at most maxChunkBytes per rank
// launch `ctas` CTAs. Steps are in ascending maxChunkBytes order.
struct LsaCtaStep {
  size_t maxChunkBytes;
  int ctas;
};

// LSA-tier CTA count for a chunk: the first step covering it, else `above`.
GIN_SDMA_AG_HD inline int lsaCtasFromLadder(size_t chunkBytes_, const LsaCtaStep* steps,
                                            size_t nSteps, int above) {
  for (size_t i = 0; steps && i < nSteps; i++) {
    if (chunkBytes_ <= steps[i].maxChunkBytes) return steps[i].ctas;
  }
  return above;
}

// Measured LSA-tier CTA ladder for one GPU architecture, keyed like ArchSdmaThreshold.
struct ArchLsaCtaLadder {
  const char* arch;
  const LsaCtaStep* steps;
  size_t nSteps;
  int above;
};

// The first table entry whose arch matches gcnArchName (see gcnArchMatches), or
// nullptr when the name is null or not in the table.
inline const ArchLsaCtaLadder* archLsaCtaLadder(const char* gcnArchName,
                                                const ArchLsaCtaLadder* table,
                                                size_t tableSize) {
  if (!gcnArchName || !table) return nullptr;
  for (size_t i = 0; i < tableSize; i++) {
    if (gcnArchMatches(gcnArchName, table[i].arch)) return &table[i];
  }
  return nullptr;
}

// Gather -D 3 LSA<->SDMA crossover in bytes per rank, per architecture.
// Architectures not in the table use kGatherSdmaThresholdDefault.
static constexpr size_t kGatherSdmaThresholdDefault = 1u << 20;
static constexpr ArchSdmaThreshold kGatherSdmaThresholdByArch[] = {
  {"gfx942", 128u << 20},
  {"gfx950", 32u << 20},
  {"gfx1250", 512u << 10},
};

inline size_t gatherArchSdmaThreshold(const char* gcnArchName) {
  return archSdmaThreshold(gcnArchName, kGatherSdmaThresholdByArch,
                           sizeof(kGatherSdmaThresholdByArch) / sizeof(kGatherSdmaThresholdByArch[0]),
                           kGatherSdmaThresholdDefault);
}

// Gather -D 3 LSA-tier CTA ladders. Every CTA runs its own LSA barrier, so small
// chunks are barrier-bound and fewer CTAs win. Measured per rank on 8x MI300X
// (gfx942): 1 CTA up to 2 KiB, 2 up to 8 KiB, 4 up to 32 KiB, 8 up to 512 KiB, 16
// above. On 8x MI350X (gfx950): 2 up to 16 KiB, 16 above. On 4x MI455X (gfx1250):
// 1 up to 8 KiB, 2 up to 32 KiB, 8 above.
static constexpr LsaCtaStep kGatherLsaCtasGfx942[] = {
  {2u << 10, 1},
  {8u << 10, 2},
  {32u << 10, 4},
  {512u << 10, 8},
};
static constexpr LsaCtaStep kGatherLsaCtasGfx950[] = {
  {16u << 10, 2},
};
static constexpr LsaCtaStep kGatherLsaCtasGfx1250[] = {
  {8u << 10, 1},
  {32u << 10, 2},
};
static constexpr ArchLsaCtaLadder kGatherLsaCtasByArch[] = {
  {"gfx942", kGatherLsaCtasGfx942, sizeof(kGatherLsaCtasGfx942) / sizeof(kGatherLsaCtasGfx942[0]), 16},
  {"gfx950", kGatherLsaCtasGfx950, sizeof(kGatherLsaCtasGfx950) / sizeof(kGatherLsaCtasGfx950[0]), 16},
  {"gfx1250", kGatherLsaCtasGfx1250, sizeof(kGatherLsaCtasGfx1250) / sizeof(kGatherLsaCtasGfx1250[0]), 8},
};

// The Gather ladder for an architecture, or nullptr when it has none.
inline const ArchLsaCtaLadder* gatherLsaCtaLadder(const char* gcnArchName) {
  return archLsaCtaLadder(gcnArchName, kGatherLsaCtasByArch,
                          sizeof(kGatherLsaCtasByArch) / sizeof(kGatherLsaCtasByArch[0]));
}

// Gather LSA-tier CTAs for a chunk: the ladder's step, or the AllGather grid
// without a ladder.
inline int gatherLsaCtas(const ArchLsaCtaLadder* ladder, size_t chunkBytes_) {
  if (!ladder) return kAllGatherCtasLsa;
  return lsaCtasFromLadder(chunkBytes_, ladder->steps, ladder->nSteps, ladder->above);
}

// Element offset of rank r's contribution within EVERY peer's AllGather recv
// buffer: rank r's send chunk lands at [r*count, r*count + count). Shared by the
// production LSA-direct kernel (AllGatherLsaDirect) and the addressing tests so a
// wrong slice offset is caught in both places rather than only self-consistently.
GIN_SDMA_AG_HD inline size_t allGatherRecvSliceOffset(int rank, size_t count) {
  return (size_t)rank * count;
}

// Gather -D 3 SDMA tier, in-place: the root's chunk already sits in its own recv
// slice, so the root skips its self-put. Offsets are bytes into the windows.
GIN_SDMA_AG_HD inline bool gatherRootSkipsSelfPut(bool isRoot, bool sameWindow, size_t sendOffset,
                                                 size_t recvOffset, int root, size_t chunkBytes_) {
  return isRoot && sameWindow &&
         sendOffset == recvOffset + allGatherRecvSliceOffset(root, chunkBytes_);
}

// Signal increments the root waits for: one per rank that puts to it.
GIN_SDMA_AG_HD inline uint64_t gatherRootExpectedSignals(int nRanks, bool rootSkipsSelfPut) {
  return (uint64_t)nRanks - (rootSkipsSelfPut ? 1 : 0);
}

// AllGather algorithm / bus bandwidth (GB/s) given the per-rank element count,
// element size, elapsed seconds and rank count. algBw counts every rank's
// contribution; busBw applies the AllGather (nranks-1)/nranks correction.
GIN_SDMA_AG_HD inline void bandwidthGBps(size_t perRankCount, size_t typeSize, double sec,
                                         int nranks, double* algBw, double* busBw) {
  const double baseBw = (double)(perRankCount * typeSize * (size_t)nranks) / 1.0e9 / sec;
  if (algBw) *algBw = baseBw;
  if (busBw) {
    const double factor = ((double)(nranks - 1)) / ((double)nranks);
    *busBw = baseBw * factor;
  }
}

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
// Host-side env resolution (unit-testable without pulling in all_gather.cu).

// CTA-count pin from env `name`, falling back to `alias` when `name` is unset or
// empty. Returns kAllGatherCtasUnset when neither holds a plain decimal count.
inline size_t parseCtasEnv(const char* name, const char* alias = nullptr) {
  const char* e = getenv(name);
  if ((!e || !e[0]) && alias) e = getenv(alias);
  if (!e || !e[0] || *e == '-') return kAllGatherCtasUnset;
  char* end = nullptr;
  unsigned long long v = strtoull(e, &end, 10);
  if (end == e || *end != '\0') return kAllGatherCtasUnset;
  if ((size_t)v == kAllGatherCtasUnset) return kAllGatherCtasUnset;
  return (size_t)v;
}

inline size_t parseAllGatherCtasEnv() {
  return parseCtasEnv(kAllGatherCtasEnv, kAllGatherCtasEnvAlias);
}

// Per-collective env `perCollName` > global kSdmaThresholdEnv > compiledDefault, parsed
// like Broadcast's thresholds ("4096", "4K", "2M"; an explicit 0 forces the SDMA tier).
inline size_t resolveSdmaThresholdFromEnv(const char* perCollName = kAllGatherSdmaThresholdEnv,
                                          size_t compiledDefault = kAllGatherSdmaThresholdDefault) {
  return gin_sdma::resolveThreshold(gin_sdma::parseSize(getenv(perCollName)),
                                    gin_sdma::parseSize(getenv(kSdmaThresholdEnv)), compiledDefault);
}

// LL per-rank chunk cap from NCCL_GIN_ANVIL_ALLGATHER_LL_MAX_BYTES ("16K", "4096"; 0 disables),
// else archDefault.
inline size_t resolveLLMaxBytesFromEnv(size_t archDefault) {
  return gin_sdma::resolveLLCap(gin_sdma::parseSize(getenv(kAllGatherLLMaxBytesEnv)),
                                archDefault, kAllGatherLLMaxBytes);
}

// LL128 per-rank chunk cap from NCCL_GIN_ANVIL_ALLGATHER_LL128_MAX_BYTES ("1M", "65536";
// 0 disables), else the architecture default; 0 where the architecture lacks the LL128
// line store or the device code was built without it (deviceHasLineStore, probed on the
// device). Clamped to kAllGatherLL128MaxBytes, rounded down to 16.
inline size_t resolveLL128MaxBytesFromEnv(const char* gcnArchName, bool deviceHasLineStore) {
  if (!deviceHasLineStore || !allGatherLL128ArchSupported(gcnArchName)) return 0;
  const size_t cap = gin_sdma::resolveLLCap(gin_sdma::parseSize(getenv(kAllGatherLL128MaxBytesEnv)),
                                            allGatherArchLL128MaxBytes(gcnArchName), kAllGatherLL128MaxBytes);
  return cap / kAllGatherLL128AlignBytes * kAllGatherLL128AlignBytes;
}

#endif  // host env helpers

}  // namespace gin_sdma_allgather

#endif  // GIN_SDMA_ALLGATHER_POLICY_H_
