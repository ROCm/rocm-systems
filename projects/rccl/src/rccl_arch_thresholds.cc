/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Per-architecture DDA/CE dispatch threshold tables and tuning index lookup.
// Moved from graph/tuning.cc to isolate RCCL-specific dispatch data from
// NVIDIA-originated graph infrastructure.

#include "rccl_arch_thresholds.h"
#include "archinfo.h"  // IsArchMatch
#include "net.h"       // rcclPrimaryNic, rcclIBNicTypeAINIC

#include <string>
#include <vector>

// Per-arch DDA/CE dispatch threshold tables.
// DDA arrays: [Broadcast=0, Reduce=1, AllGather=2, ReduceScatter=3, AllReduce=4,
//              SendRecv=5, Send=6, Recv=7, AlltoAll=8]. 0 disables that tier.
// All collectives compare total message bytes against the table values.

// gfx1250 placeholders -- validate against sweep data (AICOMRCCL-1756).
// SPX table, also used for CPX and when no partition mode is reported. DPX has its own
// copy below (rcclArchThresholds_gfx1250_dpx): a non-tuning change here (a gate such as
// forceCeScratch, a disabled slot) usually belongs in both.
// Index mapping: [Bcast=0, Reduce=1, AG=2, RS=3, AR=4, SR=5, Send=6, Recv=7, A2A=8]
static const rcclArchThresholds rcclArchThresholds_gfx1250 = {
  // ddaLLMax: DDA LL tier ceiling per collective (fabric gfx1250 only).
  .ddaLLMax = {
    16ULL*1024,          // [0] Broadcast       -- LL beats Ring 1.5-4.5x to 16K at 4-24 ranks
    0,                   // [1] Reduce          -- not used
    64ULL*1024,          // [2] AllGather         // [2] AllGather
    1ULL*1024*1024,      // [3] ReduceScatter   -- LL beats LL128 to 1M on 4-16 ranks
    1ULL*1024*1024,      // [4] AllReduce       -- the LL one-shot; peer-parallel LL128 above it
    0,                   // [5] SendRecv        -- not used
    0,                   // [6] Send            -- not used
    0,                   // [7] Recv            -- not used
    128ULL*1024,         // [8] AlltoAll        -- LL128 takes over from 256K
  },
  // ddaLL128Max: DDA LL128 tier ceiling per collective.
  // RCCL_PARAM(DdaLL128, ...) defaults to 1 (enabled); set RCCL_DDA_LL128=0 to disable.
  .ddaLL128Max = {
    32ULL*1024*1024,     // [0] Broadcast      -- DDA LL128 two-shot (SPX)
    0,                   // [1] Reduce          -- not used
    128ULL*1024*1024,    // [2] AllGather       -- beats Ring at 128M on 8-64 ranks (AICOMRCCL-2876)
    224ULL*1024*1024,    // [3] ReduceScatter   -- LL128 through 224M total below 8 ranks
    128ULL*1024*1024,    // [4] AllReduce       -- Ring from 256M on 2-16 ranks, as when the old shared
                         //                        scratch capped two-shot at ~128M (240M at 16 ranks)
    0,                   // [5] SendRecv        -- not used
    0,                   // [6] Send            -- not used
    0,                   // [7] Recv            -- not used
    64ULL*1024*1024,     // [8] AlltoAll        -- LL128 above the 128K LL ceiling; beats the TDM push from 16M to 64M
  },
  // ddaVmmMax: DDA VMM (fabric simple) tier ceiling per collective.
  // Messages above this fall to Ring/CE (or sym kernel for R2).
  .ddaVmmMax = {
    0,                   // [0] Broadcast      -- not used
    0,                   // [1] Reduce          -- not used
    0,                   // [2] AllGather       -- 0 = disabled
    0,                   // [3] ReduceScatter   -- 0 = disabled
    16ULL*1024*1024,     // [4] AllReduce
    0,                   // [5] SendRecv        -- not used
    0,                   // [6] Send            -- not used
    0,                   // [7] Recv            -- not used
    256ULL*1024*1024,    // [8] AlltoAll        -- TDM push above the 64M LL128 ceiling; Direct p2p above 256M
  },
  // ddaVmmMaxR2: DDA VMM cap when recv buffer is registered (R2 mode).
  // DDA is gated on !symEligible (AR: !symkRequested) on every arch, including
  // gfx1250 fabric; R2 sum takes DDA below symMinR2, on a GIN yield, and when symkWithdrawn (rccl_wrap.cc).
  // A non-zero entry only shortens DDA when recv is registered and that gate still passes. 0 means use ddaVmmMax.
  .ddaVmmMaxR2 = {
    0,                   // [0] Broadcast      -- not used
    0,                   // [1] Reduce          -- not used
    0,                   // [2] AllGather       -- not used
    0,                   // [3] ReduceScatter   -- not used
    4ULL*1024*1024,      // [4] AllReduce
    0,                   // [5] SendRecv        -- not used
    0,                   // [6] Send            -- not used
    0,                   // [7] Recv            -- not used
    0,                   // [8] AlltoAll        -- not used
  },
  // ddaVmmMaxGraph: DDA VMM cap during graph capture (graphCapturingHint=true).
  // CE AllReduce is blocked by graphModeSeen latch during graph captures.
  // Extending DDA VMM for AR lets DDA fill the window CE would otherwise absorb.
  // 0 means use ddaVmmMax (no graph-specific override for that collective).
  .ddaVmmMaxGraph = {
    0,                   // [0] Broadcast      -- not used
    0,                   // [1] Reduce          -- not used
    0,                   // [2] AllGather       -- not used
    0,                   // [3] ReduceScatter   -- not used
    32ULL*1024*1024,    // [4] AllReduce
    0,                   // [5] SendRecv        -- not used
    0,                   // [6] Send            -- not used
    0,                   // [7] Recv            -- not used
    0,                   // [8] AlltoAll        -- not used
  },
  // ceNonRegMin: lower bound for CE-Scratch window per collective (-R 0).
  // 0 = disabled for that collective.
  .ceNonRegMin = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather       -- 0 = disabled
    0,                    // [3] ReduceScatter   -- not used
    0,                    // [4] AllReduce       -- not used
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- not used
  },
  // ceNonRegMax: upper bound for CE-Scratch window per collective (-R 0).
  // AR: 0 = 2-shot off. ceARTmpBuf stays at the default 256 MiB unless this entry is larger.
  .ceNonRegMax = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather       -- 0 = disabled
    0,                    // [3] ReduceScatter   -- not used
    0,                    // [4] AllReduce       -- 0 = 2-shot off
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- not used
  },
  // ceRegMin: registered CE lower bound per collective (-R 2). 0 = no lower bound.
  // Independent of ceNonRegMin (the non-registered / staging path).
  .ceRegMin = {
    0,                             // [0] Broadcast      -- not used
    0,                             // [1] Reduce          -- not used
    0,                             // [2] AllGather
    0,                             // [3] ReduceScatter   -- not used
    0,                             // [4] AllReduce
    0,                             // [5] SendRecv        -- not used
    0,                             // [6] Send            -- not used
    0,                             // [7] Recv            -- not used
    0,                             // [8] AlltoAll        -- not used
  },
  // ceRegMax: registered CE upper bound per collective (-R 2).
  .ceRegMax = {
    0,                             // [0] Broadcast      -- not used
    0,                             // [1] Reduce          -- not used
    32ULL*1024*1024,               // [2] AllGather       -- types DDA cannot run: CE beats Ring up to 7x to 32M, Ring
                                   //                        beats CE from 64M; DDA / TDM / symk run the others first (SPX)
    0,                             // [3] ReduceScatter   -- not used
    4ULL*1024*1024,                // [4] AllReduce       -- non-sum ops below symMinR2; symk or Ring beats CE 1.4-2x from 8M (SPX)
    0,                             // [5] SendRecv        -- not used
    0,                             // [6] Send            -- not used
    0,                             // [7] Recv            -- not used
    0,                             // [8] AlltoAll        -- not used
  },
  // symMaxR2: suppress symk in favour of CE-registered when recv is registered and
  // msg > threshold. kThreshUnlimited = no suppression; non-zero literal = byte cap;
  // 0 = always suppress (symk not used for this collective on gfx1250).
  .symMaxR2 = {
    0,                    // [0] Broadcast      -- not used on gfx1250
    0,                    // [1] Reduce          -- not used on gfx1250
    2ULL*1024*1024,       // [2] AllGather
    0,                    // [3] ReduceScatter   -- symk loses 2-5x to DDA / Ring from 2M up (4 ranks)
    0,                    // [4] AllReduce
    0,                    // [5] SendRecv        -- not used on gfx1250
    0,                    // [6] Send            -- not used on gfx1250
    0,                    // [7] Recv            -- not used on gfx1250
    0,                    // [8] AlltoAll        -- not used on gfx1250
  },
  // Graph capture: CE is blocked, so symk or DDA wins. kThreshUnlimited = no suppression;
  // non-zero literal = byte cap above which symk is withdrawn so DDA can win instead;
  // 0 = always suppress (symk not used for this collective on gfx1250).
  .symMaxR2Graph = {
    0,                    // [0] Broadcast      -- not used on gfx1250
    0,                    // [1] Reduce          -- not used on gfx1250
    2ULL*1024*1024,       // [2] AllGather
    0,                    // [3] ReduceScatter   -- symk loses 2-5x to DDA / Ring from 2M up (4 ranks)
    0,                    // [4] AllReduce
    0,                    // [5] SendRecv        -- not used on gfx1250
    0,                    // [6] Send            -- not used on gfx1250
    0,                    // [7] Recv            -- not used on gfx1250
    0,                    // [8] AlltoAll        -- not used on gfx1250
  },
  // symMinR2: suppress symk below this size for R2 buffers so DDA wins in that sub-range.
  // kThreshUnlimited = always suppress (totalBytes < SIZE_MAX always true) for unused collectives.
  .symMinR2 = {
    kThreshUnlimited,     // [0] Broadcast      -- not used on gfx1250
    kThreshUnlimited,     // [1] Reduce          -- not used on gfx1250
    128ULL*1024,          // [2] AllGather
    2ULL*1024*1024,       // [3] ReduceScatter
    8ULL*1024*1024,       // [4] AllReduce
    kThreshUnlimited,     // [5] SendRecv        -- not used on gfx1250
    kThreshUnlimited,     // [6] Send            -- not used on gfx1250
    kThreshUnlimited,     // [7] Recv            -- not used on gfx1250
    kThreshUnlimited,     // [8] AlltoAll        -- not used on gfx1250
  },
  // symTdm*: [2] AllGather -- TDM beats DDA LL128 from 64M; eagerly DDA LL128 or Ring takes over past 128M.
  // Under graph capture TDM beats Ring to 4G in one tray and to 1G across trays (Ring wins from 2G).
  .symTdmMinR2 = {0, 0, 64ULL*1024*1024, 0, 0, 0, 0, 0, 0},
  .symTdmMaxR2 = {0, 0, 128ULL*1024*1024, 0, 0, 0, 0, 0, 0},
  .symTdmMaxR2Graph = {0, 0, 4096ULL*1024*1024, 0, 0, 0, 0, 0, 0},
  .symTdmCrossTrayMaxR2 = {0, 0, 1024ULL*1024*1024, 0, 0, 0, 0, 0, 0},
  // In-tray (2-4 rank) symk 128K-2M loses to DDA by 2-4x for fp32/fp16/fp8. Cross-tray symk is already off.
  // Must exceed symMaxR2 to cover the window.
  .agSymMinR2WhenDda = 4ULL*1024*1024,
  // symk beats Ring from symMinR2 to 256K elements per rank from 16 ranks: fp32 to 16M on 16 and 32M on 32,
  // bf16 to 8M on 16 and 16M on 32. On 8 ranks Ring beats it 1.1x at 8M (SPX). Capped at 32M, the largest size
  // measured, on 64+ ranks.
  .arSymMaxR2PerRankElems = 256ULL*1024,
  .arSymMaxR2MinRanks = 16,
  .arSymMaxR2MaxBytes = 32ULL*1024*1024,
  // Rank-scaled caps from the 8-64 rank H13 sweep, AICOMRCCL-1756. The
  // crossovers move with the per-rank share, so on 8+ rank comms these replace the
  // totals above (which stay in force for smaller comms).
  .ddaLLMaxPerRank = {
    0,                   // [0] Broadcast      -- not used
    0,                   // [1] Reduce          -- not used
    16ULL*1024,          // [2] AllGather       -- LL beats LL128 to 128K/256K/512K/1M at 8/16/32/64
    0,                   // [3] ReduceScatter   -- ddaLLMax total: LL128 takes over at 2M-4M on 8 and 16 ranks,
                         //                        and LL runs to 2M from 32 ranks (ddaRsLLLargeComm*)
    0,                   // [4] AllReduce       -- not rank-scaled: LL stops at 1M at every rank count
    0,                   // [5] SendRecv        -- not used
    0,                   // [6] Send            -- not used
    0,                   // [7] Recv            -- not used
    0,                   // [8] AlltoAll        -- unchanged
  },
  .ddaLL128MaxPerRank = {
    0,                   // [0] Broadcast      -- not used
    0,                   // [1] Reduce          -- not used
    16ULL*1024*1024,     // [2] AllGather       -- 128M at 8 ranks, 256M (clipped) from 16
    32ULL*1024*1024,     // [3] ReduceScatter   -- 256M (clipped) from 8 ranks: LL128 beats Ring to 256M at 8 and 16
    0,                   // [4] AllReduce       -- ddaLL128Max total
    0,                   // [5] SendRecv        -- not used
    0,                   // [6] Send            -- not used
    0,                   // [7] Recv            -- not used
    0,                   // [8] AlltoAll        -- unchanged
  },
  .ddaVmmMaxPerRank = {
    0,                   // [0] Broadcast      -- not used
    0,                   // [1] Reduce          -- not used
    0,                   // [2] AllGather       -- VMM off
    2ULL*1024*1024,      // [3] ReduceScatter   -- VMM beats Ring 1.2-1.9x to 16M/32M/64M/128M
    0,                   // [4] AllReduce       -- ddaVmmMax total (see ddaArVmmFirst*)
    0,                   // [5] SendRecv        -- not used
    0,                   // [6] Send            -- not used
    0,                   // [7] Recv            -- not used
    0,                   // [8] AlltoAll        -- ddaVmmMax total
  },
  .rankScaledMinRanks = 8,
  .rankScaledMaxBytes = 256ULL*1024*1024,
  // Off: peer-parallel LL128 beats AllReduce VMM 2.3-3.4x between 4M and 16M on 32 ranks, so VMM no longer
  // goes ahead of the LL tiers.
  .ddaArVmmFirstMinRanks = 0,
  .ddaArVmmFirstMinBytes = 0,
  .ddaArVmmFirstMaxPerRank = 0,
  // LL128 one-shot beats the peer-parallel two-shot to 1M / 512K / 256K at 4 / 8 / 16 ranks, i.e. 4M / nRanks.
  .ddaArLL128OneShotRankBytes = 4ULL*1024*1024,
  // Registered sum AllReduce past symMinR2: DDA beats Ring in capture to max(32M, n x 2M)
  // and CE-registered eager on whole 512K-1M shards.
  .ddaArRegCaptureMinBytes = 32ULL*1024*1024,
  .ddaArRegCapturePerRankBytes = 2ULL*1024*1024,
  .ddaArRegEagerMinShardBytes = 512ULL*1024,
  .ddaArRegEagerMaxShardBytes = 1ULL*1024*1024,
  // 4, 8 and 16 ranks (1-4 SPX nodes): 256-thread DDA LL one-shot blocks beat 512 by 1.1-1.4x at 4K-1M. Every count
  // up to 16 takes them, so the others are extrapolated; on 13-15 ranks that also moves about 4K-170K from the spread
  // to the one-shot, as 4K-128K does on 16. On 32 ranks the 512-thread spread runs those sizes either way.
  .ddaNarrowThreads = 256,
  .ddaNarrowMaxRanks = 16,
  // 32 ranks (8 SPX nodes), against the peer-parallel DDA LL128 AllReduce: the LL spread is 1.1x faster at 2M, and
  // Ring LL128 1.1x at 128M and 1.15x at 256M; DDA LL128 keeps 4M-64M.
  .ddaLargeCommMinRanks = 32,
  .ddaLargeCommMaxRanks = 32,
  .ddaLargeCommLLMaxPerRank = {0, 0, 0, 0, 64ULL*1024, 0, 0, 0, 0},             // [4] AR 2M
  .ddaLargeCommLL128MaxPerRank = {0, 0, 0, 0, 2ULL*1024*1024, 0, 0, 0, 0},      // [4] AR 64M
  .ddaLargeCommArLLOneShotMax = 2ULL*1024*1024,
  // VMM peaks at 128 / 128 / 64 / 32 blocks on 8 / 16 / 32 / 64 ranks.
  .ddaVmmBlockBudget = 2048,
  .ddaVmmMinBlocks = 32,
  .ddaVmmMaxBlocks = 128,
  .ddaLL128BcTwoShotThreads = 256,  // two-shot broadcast: 256 threads
  // ReduceScatter LL128 block size: 256 threads beat 512 at 8M-128M on 4-32 ranks.
  .ddaRsLL128Threads = 256,
  // ReduceScatter LL128 kernel crossover by shard and message size.
  .ddaRsLL128PeerMaxShard = 512ULL*1024,
  .ddaRsLL128PeerMaxShardPerRank = 64ULL*1024,
  .ddaRsLL128PeerMaxBytes = 32ULL*1024*1024,
  // ReduceScatter LL128 beats Ring to 512M on large comms.
  .ddaRsLL128LargeCommMinRanks = 32,
  .ddaRsLL128LargeCommMaxBytes = 512ULL*1024*1024,
  // ReduceScatter LL beats LL128 to 2M on large comms.
  .ddaRsLLLargeCommMinRanks = 32,
  .ddaRsLLLargeCommMaxBytes = 2ULL*1024*1024,
  // Ring / Tree crossovers, same sweep (AllReduce LL128: AICOMRCCL-2874/2875).
  .arRingLL128MaxPerRank = 32ULL*1024*1024,       // Ring LL128 beats Simple to 256M/512M/1G/2G at 8-64
  .arTreeLL128Unlimited = true,                   // Tree LL128 beats Tree Simple 1.3-2.9x at 32M-16G
  .arTreeMaxPerRank = 1ULL*1024*1024,             // Tree beats Ring 1.4-2.3x to 8M/16M/32M/64M
  .arTreeLLMaxPerRank = 32ULL*1024,               // Tree LL beats LL128 1.2-1.6x to 256K/512K/1M/2M
  .agRingLL128MaxPerRank = 64ULL*1024*1024,       // Ring LL128 beats Simple to 512M/1G/2G/4G
  .rsRingLL128MinPerRank = 512ULL*1024,           // Ring LL128 beats LL from 1M per rank
  .rsRingLL128MaxPerRank = 8ULL*1024*1024,        // 2/4-byte types: Simple wins past 8M per rank
  .rsRingLL128MaxPerRank1B = 32ULL*1024*1024,     // fp8: LL128 holds to 32M per rank
  .rsRingSimpleCappedMaxPerRank = 32ULL*1024*1024,// 128 channels beat 192 by 1.1-1.3x in (8M, 32M]
  .rsRingSimpleCappedChannels = 128,
  // 8-32 ranks (2-8 SPX nodes): Ring LL128 beats Simple 1.08-1.16x to 256M/512M/1G (rccl-tests -R 0,
  // median of 2-5). Above the DDA LL128 caps that is 512M on 16 ranks and 1G on 32, 1.1x each.
  .rsSmallCommMaxRanks = 32,
  .rsSmallCommRingLL128MaxPerRank = 32ULL*1024*1024,
  .rsDdaLL128NarrowMaxPerRank = 1ULL*1024*1024,   // batched shards to 1M start at 128 threads: 512K-1M at 8 and 64
  .rsDdaLL128PackSlices = true,                    // larger batched shards pack slices while that adds no pass
  // Two soft MNNVL cliques of 16 ranks (fp8 and bf16): Ring LL128 beats Simple 1.2-2.3x to 32M per rank,
  // Simple wins from 48M.
  .agRingLL128MaxPerRankMultiNode = 32ULL*1024*1024,
  .rsRingLL128MaxPerRankMultiNode = 32ULL*1024*1024,
  // CE-Scratch trails the DDA / Ring / Direct kernels it displaces between the DDA
  // ceiling and the scratch size (nRanks x 64 MiB) (AICOMRCCL-2876).
  .forceCeScratch = false,
  // Zero: keep tuning_model_11's per-rank broadcast ranges.
  .bcRingLLMaxBytes = 0,
  .bcRingLL128MaxBytes = 0,
  // Zero: unmeasured, keep the tuning model.
  .bcSingleNodeRingLLBaseBytes = 0,
  .bcSingleNodeRingLLChannelPowHalves = 0,
  .bcSingleNodeRingLLHopPowHalves = 0,
  .bcSingleNodeRingLLCapBytes = 0,
  .ddaIpcBankedScratch = false,
  .ddaIpcGeom = {},
  // DDA IPC AllReduce does not run on gfx1250 (it takes the fabric path).
  .ddaArTreeKernelCopyMaxBytes = 0,
};

// gfx1250 in DPX mode (each GPU split into two partitions), picked by
// RCCL_TUNING_PARTITION_MODE. Started as a copy of the SPX table above; change entries
// here, not there, to tune DPX. Entries marked (DPX) were re-measured on DPX
// nodes at 8/16/32 ranks (rccl-tests -n 10, median of 3 rounds); the other per-entry
// notes are still the SPX measurements.
// Index mapping: [Bcast=0, Reduce=1, AG=2, RS=3, AR=4, SR=5, Send=6, Recv=7, A2A=8]
static const rcclArchThresholds rcclArchThresholds_gfx1250_dpx = {
  // ddaLLMax: DDA LL tier ceiling per collective (fabric gfx1250 only).
  .ddaLLMax = {
    16ULL*1024,          // [0] Broadcast       -- LL beats Ring 1.9x to 16K at 16 ranks (128K at 8)
    0,                   // [1] Reduce          -- not used
    512ULL*1024,         // [2] AllGather       -- below 16 ranks (LL beats LL128 to 512K on 8); from 16 the
                         //                        large-comm entry sets the cap (DPX)
    1ULL*1024*1024,      // [3] ReduceScatter   -- LL beats LL128 to 1M on 4-16 ranks (DPX)
    32ULL*1024*1024,     // [4] AllReduce
    0,                   // [5] SendRecv        -- not used
    0,                   // [6] Send            -- not used
    0,                   // [7] Recv            -- not used
    128ULL*1024,         // [8] AlltoAll        -- LL128 takes over from 256K (DPX)
  },
  // ddaLL128Max: DDA LL128 tier ceiling per collective.
  // RCCL_PARAM(DdaLL128, ...) defaults to 1 (enabled); set RCCL_DDA_LL128=0 to disable.
  .ddaLL128Max = {
    8ULL*1024*1024,      // [0] Broadcast      -- DDA LL128 two-shot through 8M (DPX)
    0,                   // [1] Reduce          -- not used
    32ULL*1024*1024,     // [2] AllGather       -- Ring LL128 beats it 1.12-1.27x at 64M on 8/32 ranks (DPX)
    4ULL*1024*1024,      // [3] ReduceScatter   -- below 8 ranks: LL128 through 1 MiB/rank at 4 GPUs.
                         //                        VMM covers 4-8 MiB total there (DPX)
    128ULL*1024*1024,    // [4] AllReduce       -- Ring beats two-shot 1.6x at 256M on 8/16 ranks (DPX)
    0,                   // [5] SendRecv        -- not used
    0,                   // [6] Send            -- not used
    0,                   // [7] Recv            -- not used
    16ULL*1024*1024,     // [8] AlltoAll        -- LL128 above the 128K LL ceiling, DDA VMM above 16M (DPX)
  },
  // ddaVmmMax: DDA VMM (fabric simple) tier ceiling per collective.
  // Messages above this fall to Ring/CE (or sym kernel for R2).
  .ddaVmmMax = {
    0,                   // [0] Broadcast      -- not used
    0,                   // [1] Reduce          -- not used
    0,                   // [2] AllGather       -- 0 = disabled
    8ULL*1024*1024,      // [3] ReduceScatter   -- Ring LL128 beats VMM 2.1x at 16M on 8 ranks; from 8 ranks
                         //                        the LL128 per-rank tier covers to 8M, so VMM runs below 8 ranks (DPX)
    16ULL*1024*1024,     // [4] AllReduce
    0,                   // [5] SendRecv        -- not used
    0,                   // [6] Send            -- not used
    0,                   // [7] Recv            -- not used
    256ULL*1024*1024,    // [8] AlltoAll        -- 256MB
  },
  // ddaVmmMaxR2: DDA VMM cap when recv buffer is registered (R2 mode).
  // DDA is gated on !symEligible (AR: !symkRequested) on every arch, including
  // gfx1250 fabric; R2 sum takes DDA below symMinR2, on a GIN yield, and when symkWithdrawn (rccl_wrap.cc).
  // A non-zero entry only shortens DDA when recv is registered and that gate still passes. 0 means use ddaVmmMax.
  .ddaVmmMaxR2 = {
    0,                   // [0] Broadcast      -- not used
    0,                   // [1] Reduce          -- not used
    0,                   // [2] AllGather       -- not used
    0,                   // [3] ReduceScatter   -- not used
    4ULL*1024*1024,      // [4] AllReduce
    0,                   // [5] SendRecv        -- not used
    0,                   // [6] Send            -- not used
    0,                   // [7] Recv            -- not used
    0,                   // [8] AlltoAll        -- not used
  },
  // ddaVmmMaxGraph: DDA VMM cap during graph capture (graphCapturingHint=true).
  // CE AllReduce is blocked by graphModeSeen latch during graph captures.
  // Extending DDA VMM for AR lets DDA fill the window CE would otherwise absorb.
  // 0 means use ddaVmmMax (no graph-specific override for that collective).
  .ddaVmmMaxGraph = {
    0,                   // [0] Broadcast      -- not used
    0,                   // [1] Reduce          -- not used
    0,                   // [2] AllGather       -- not used
    0,                   // [3] ReduceScatter   -- not used
    32ULL*1024*1024,    // [4] AllReduce
    0,                   // [5] SendRecv        -- not used
    0,                   // [6] Send            -- not used
    0,                   // [7] Recv            -- not used
    0,                   // [8] AlltoAll        -- not used
  },
  // ceNonRegMin: lower bound for CE-Scratch window per collective (-R 0).
  // 0 = disabled for that collective.
  .ceNonRegMin = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather       -- 0 = disabled
    0,                    // [3] ReduceScatter   -- not used
    0,                    // [4] AllReduce       -- not used
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- not used
  },
  // ceNonRegMax: upper bound for CE-Scratch window per collective (-R 0).
  // AR: 0 = 2-shot off. ceARTmpBuf stays at the default 256 MiB unless this entry is larger.
  .ceNonRegMax = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather       -- 0 = disabled
    0,                    // [3] ReduceScatter   -- not used
    0,                    // [4] AllReduce       -- 0 = 2-shot off
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- not used
  },
  // ceRegMax: registered CE upper bound per collective (-R 2).
  .ceRegMax = {
    0,                             // [0] Broadcast      -- not used
    0,                             // [1] Reduce          -- not used
    0,                             // [2] AllGather       -- 0 = disabled: hier symk beats CE 2.5-4x from 16M, Ring 2.4x (DPX)
    0,                             // [3] ReduceScatter   -- not used
    4ULL*1024*1024,                // [4] AllReduce       -- non-sum ops below symMinR2; symk or Ring beats CE 1.3-3.4x from 8M (DPX)
    0,                             // [5] SendRecv        -- not used
    0,                             // [6] Send            -- not used
    0,                             // [7] Recv            -- not used
    0,                             // [8] AlltoAll        -- not used
  },
  // symMaxR2: suppress symk in favour of CE-registered when recv is registered and
  // msg > threshold. kThreshUnlimited = no suppression; non-zero literal = byte cap;
  // 0 = always suppress (symk not used for this collective on gfx1250).
  .symMaxR2 = {
    0,                    // [0] Broadcast      -- not used on gfx1250
    0,                    // [1] Reduce          -- not used on gfx1250
    2ULL*1024*1024,       // [2] AllGather
    kThreshUnlimited,     // [3] ReduceScatter
    0,                    // [4] AllReduce       -- eager cap from arSymMaxR2PerRankElems (DPX)
    0,                    // [5] SendRecv        -- not used on gfx1250
    0,                    // [6] Send            -- not used on gfx1250
    0,                    // [7] Recv            -- not used on gfx1250
    0,                    // [8] AlltoAll        -- not used on gfx1250
  },
  // Graph capture: CE is blocked, so symk or DDA wins. kThreshUnlimited = no suppression;
  // non-zero literal = byte cap above which symk is withdrawn so DDA can win instead;
  // 0 = always suppress (symk not used for this collective on gfx1250).
  .symMaxR2Graph = {
    0,                    // [0] Broadcast      -- not used on gfx1250
    0,                    // [1] Reduce          -- not used on gfx1250
    2ULL*1024*1024,       // [2] AllGather
    kThreshUnlimited,     // [3] ReduceScatter
    0,                    // [4] AllReduce
    0,                    // [5] SendRecv        -- not used on gfx1250
    0,                    // [6] Send            -- not used on gfx1250
    0,                    // [7] Recv            -- not used on gfx1250
    0,                    // [8] AlltoAll        -- not used on gfx1250
  },
  // symMinR2: suppress symk below this size for R2 buffers so DDA wins in that sub-range.
  // kThreshUnlimited = always suppress (totalBytes < SIZE_MAX always true) for unused collectives.
  .symMinR2 = {
    kThreshUnlimited,     // [0] Broadcast      -- not used on gfx1250
    kThreshUnlimited,     // [1] Reduce          -- not used on gfx1250
    128ULL*1024,          // [2] AllGather
    32ULL*1024*1024,      // [3] ReduceScatter   -- R2 Sum below 16 ranks (then symMinR2LargeCommPerRank): DDA
                          //                        or Ring beats symk to 16M on 8. Avg/grouped: symMinR2NoDda
    8ULL*1024*1024,       // [4] AllReduce
    kThreshUnlimited,     // [5] SendRecv        -- not used on gfx1250
    kThreshUnlimited,     // [6] Send            -- not used on gfx1250
    kThreshUnlimited,     // [7] Recv            -- not used on gfx1250
    kThreshUnlimited,     // [8] AlltoAll        -- not used on gfx1250
  },
  .symMinR2NoDda = {
    0,                    // [0] Broadcast       -- 0 = use symMinR2
    0,                    // [1] Reduce          -- 0 = use symMinR2
    0,                    // [2] AllGather       -- 0 = use symMinR2
    2ULL*1024*1024,       // [3] ReduceScatter   -- Avg and grouped calls: symk vs Ring (DPX)
    0,                    // [4] AllReduce       -- 0 = use symMinR2
    0,                    // [5] SendRecv        -- 0 = use symMinR2
    0,                    // [6] Send            -- 0 = use symMinR2
    0,                    // [7] Recv            -- 0 = use symMinR2
    0,                    // [8] AlltoAll        -- 0 = use symMinR2
  },
  .symMinR2LargeCommPerRank = {
    0,                    // [0] Broadcast       -- 0 = use symMinR2
    0,                    // [1] Reduce          -- 0 = use symMinR2
    0,                    // [2] AllGather       -- 0 = use symMinR2
    1ULL*1024*1024,       // [3] ReduceScatter   -- 16 and 32 ranks: DDA beats symk to 512K/rank, symk wins from
                          //                        1M/rank; 8 ranks keeps symMinR2, where Ring beats symk (DPX)
    0,                    // [4] AllReduce       -- 0 = use symMinR2
    0,                    // [5] SendRecv        -- 0 = use symMinR2
    0,                    // [6] Send            -- 0 = use symMinR2
    0,                    // [7] Recv            -- 0 = use symMinR2
    0,                    // [8] AlltoAll        -- 0 = use symMinR2
  },
  .agHierSymMinR2 = 16ULL*1024*1024,
  .agHierSymMaxR2 = kThreshUnlimited,
  .arHierSymMinR2 = 8ULL*1024*1024,
  .arHierSymMinR2MultiNode = 2ULL*1024*1024,
  .arHierSymMaxR2 = kThreshUnlimited,
  // symk beats Ring from symMinR2 to 128K elements per rank: fp32 to 8M on 16 ranks, 16M on 32 and 32M on 64;
  // bf16 to 8M on 32 and 16M on 64 (DPX). Capped at 32M, the largest size measured, past 64 ranks.
  .arSymMaxR2PerRankElems = 128ULL*1024,
  .arSymMaxR2MaxBytes = 32ULL*1024*1024,
  // Rank-scaled caps from the 8-64 rank H13 sweep, AICOMRCCL-1756. The
  // crossovers move with the per-rank share, so on 8+ rank comms these replace the
  // totals above (which stay in force for smaller comms).
  .ddaLLMaxPerRank = {
    0,                   // [0] Broadcast      -- not used
    0,                   // [1] Reduce          -- not used
    0,                   // [2] AllGather       -- ddaLLMax total below the large-comm range (DPX)
    0,                   // [3] ReduceScatter   -- ddaLLMax total, and LL runs to 2M from 32 ranks
                         //                        (ddaRsLLLargeComm*) (DPX)
    1ULL*1024*1024,      // [4] AllReduce       -- LL two-shot beats LL128 1.4-1.9x to 8M/16M/32M/64M
    0,                   // [5] SendRecv        -- not used
    0,                   // [6] Send            -- not used
    0,                   // [7] Recv            -- not used
    0,                   // [8] AlltoAll        -- unchanged
  },
  .ddaLL128MaxPerRank = {
    0,                   // [0] Broadcast      -- not used
    0,                   // [1] Reduce          -- not used
    0,                   // [2] AllGather       -- ddaLL128Max total (DPX)
    1ULL*1024*1024,      // [3] ReduceScatter   -- beats Ring through 16M/32M at 16/32 (1M/rank);
                         //                        Ring LL128 wins from 32M/64M (DPX)
    0,                   // [4] AllReduce       -- ddaLL128Max total
    0,                   // [5] SendRecv        -- not used
    0,                   // [6] Send            -- not used
    0,                   // [7] Recv            -- not used
    0,                   // [8] AlltoAll        -- unchanged
  },
  .ddaVmmMaxPerRank = {
    0,                   // [0] Broadcast      -- not used
    0,                   // [1] Reduce          -- not used
    0,                   // [2] AllGather       -- VMM off
    0,                   // [3] ReduceScatter   -- ddaVmmMax total: Ring LL128 beats VMM 1.3-1.5x at
                         //                        32M/64M on 16/32 ranks (DPX)
    0,                   // [4] AllReduce       -- ddaVmmMax total (see ddaArVmmFirst*)
    0,                   // [5] SendRecv        -- not used
    0,                   // [6] Send            -- not used
    0,                   // [7] Recv            -- not used
    0,                   // [8] AlltoAll        -- ddaVmmMax total
  },
  .rankScaledMinRanks = 8,
  .rankScaledMaxBytes = 256ULL*1024*1024,
  // From 32 ranks, AllReduce VMM beats LL two-shot between 2M and nRanks x 256K; above that LL
  // two-shot wins 1.2-1.3x (16M on 32 ranks) (DPX).
  .ddaArVmmFirstMinRanks = 32,
  .ddaArVmmFirstMinBytes = 2ULL*1024*1024,
  .ddaArVmmFirstMaxPerRank = 256ULL*1024,
  // Registered sum AllReduce re-route to DDA: not measured on DPX, so it stays off.
  .ddaArRegCaptureMinBytes = 0,
  .ddaArRegCapturePerRankBytes = 0,
  .ddaArRegEagerMinShardBytes = 0,
  .ddaArRegEagerMaxShardBytes = 0,
  // From 16 ranks: the AllGather LL cap (the crossover falls faster than 1/nRanks) and symMinR2LargeCommPerRank.
  .ddaLargeCommMinRanks = 16,
  .ddaLargeCommMaxRanks = 1024,
  .ddaLargeCommLLMaxPerRank = {0, 0, 8ULL*1024, 0, 0, 0, 0, 0, 0},           // [2] AG 128K at 16, 256K at 32
  // VMM peaks at 128 / 128 / 64 / 32 blocks on 8 / 16 / 32 / 64 ranks.
  .ddaVmmBlockBudget = 2048,
  .ddaVmmMinBlocks = 32,
  .ddaVmmMaxBlocks = 128,
  // AllGather LL128 block size and block cap (DPX).
  .ddaAgLL128Threads = 256,
  .ddaAgLL128ThreadsMinBytes = 4ULL*1024*1024,
  .ddaAgLL128ThreadsMaxBytes = 32ULL*1024*1024,
  .ddaAgLL128MaxBlocks = 75,
  .ddaAgLL128MaxBlocksMinBytes = 1ULL*1024*1024,
  .ddaAgLL128MaxBlocksMaxBytes = 32ULL*1024*1024,
  // AllToAll LL128 block cap from 256 KiB to 16 MiB. Rounded to a multiple of the peer count:
  // 70 / 60 / 62 / 63 blocks at 8 / 16 / 32 / 64 ranks (DPX).
  .ddaA2aLL128MaxBlocks = 72,
  .ddaA2aLL128MaxBlocksMinBytes = 256ULL*1024,
  .ddaA2aLL128MaxBlocksMaxBytes = 16ULL*1024*1024,
  // Hierarchical AllGather on unregistered buffers, ahead of LL128, from 32 MiB of total receive on comms of up to
  // 16 ranks and from 16 MiB on larger comms; up to 1 GiB on comms of fewer than 4 nodes, up to 512 MiB on 4 or
  // more nodes. Other messages fall through to the other tiers.
  .ddaAgHierMinBytes = 32ULL*1024*1024,
  .ddaAgHierMaxBytes = 1024ULL*1024*1024,
  .ddaAgHierSmallCommMaxRanks = 16,
  .ddaAgHierLargeCommMinBytes = 16ULL*1024*1024,
  .ddaAgHierManyNodes = 4,
  .ddaAgHierManyNodesMaxBytes = 512ULL*1024*1024,
  .ddaAgHierScratchBytes = 512ULL*1024*1024,

  .ddaLL128BcTwoShotThreads = 256,  // two-shot broadcast: 256 threads
  // ReduceScatter LL128 block size, LL128 kernel crossover, and the LL cap on large comms.
  .ddaRsLL128Threads = 256,
  .ddaRsLL128PeerMaxShard = 512ULL*1024,
  .ddaRsLL128PeerMaxShardPerRank = 64ULL*1024,
  .ddaRsLL128PeerMaxBytes = 32ULL*1024*1024,
  .ddaRsLLLargeCommMinRanks = 32,
  .ddaRsLLLargeCommMaxBytes = 2ULL*1024*1024,
  // Ring / Tree crossovers, same sweep (AllReduce LL128: AICOMRCCL-2874/2875).
  .arRingLL128MaxPerRank = 16ULL*1024*1024,       // Ring Simple beats LL128 1.1-1.3x from 256M/512M/1G
                                                  // at 8/16/32 (DPX)
  .arTreeLL128Unlimited = true,                   // Tree LL128 beats Tree Simple 1.3-2.9x at 32M-16G
  .arTreeMaxPerRank = 1ULL*1024*1024,             // Tree beats Ring 1.4-2.3x to 8M/16M/32M/64M
  .arTreeLLMaxPerRank = 256ULL*1024,              // Tree LL beats LL128 1.3-2.1x to 2M/4M/8M at 8/16/32
                                                  // (fp8, DPX)
  .agRingLL128MaxPerRank = 16ULL*1024*1024,       // Ring Simple beats LL128 1.2-1.4x from 256M/1G/2G
                                                  // at 8/16/32 (DPX)
  .rsRingLL128MinPerRank = 1ULL*1024*1024,        // Ring LL beats LL128 1.1-1.2x to 1M per rank
                                                  // (fp8 at 16/32 ranks, DPX)
  .rsRingLL128MaxPerRank = 8ULL*1024*1024,        // 2/4-byte types: Simple wins past 8M per rank
  .rsRingLL128MaxPerRank1B = 16ULL*1024*1024,     // fp8: Ring Simple beats LL128 1.2-1.3x from 32M per
                                                  // rank (DPX)
  .rsRingSimpleCappedMaxPerRank = 32ULL*1024*1024,// 128 channels beat 192 by 1.1-1.3x in (8M, 32M]
  .rsRingSimpleCappedChannels = 128,
  // CE-Scratch trails the DDA / Ring / Direct kernels it displaces between the DDA
  // ceiling and the scratch size (nRanks x 64 MiB) (AICOMRCCL-2876).
  .forceCeScratch = false,
  // Total message bytes at every node count. See rcclArchThresholds.
  .bcRingLLMaxBytes = 16ULL*1024,
  .bcRingLL128MaxBytes = 512ULL*1024*1024,
  // Unused: the total-byte ceilings above take precedence.
  .bcSingleNodeRingLLBaseBytes = 0,
  .bcSingleNodeRingLLChannelPowHalves = 0,
  .bcSingleNodeRingLLHopPowHalves = 0,
  .bcSingleNodeRingLLCapBytes = 0,
  .ddaIpcBankedScratch = false,
  .ddaIpcGeom = {},
  // DDA IPC AllReduce does not run on gfx1250 (it takes the fabric path).
  .ddaArTreeKernelCopyMaxBytes = 0,
};

// gfx950: DDA-IPC cap is 64 MiB for AG, 128 MiB for AR/RS, 4 MiB for AlltoAll and 256 KiB for Broadcast. No fabric
// LL/LL128.
static const rcclArchThresholds rcclArchThresholds_gfx950 = {
  // ddaLLMax: no fabric LL on gfx950.
  .ddaLLMax = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather       -- no fabric LL
    0,                    // [3] ReduceScatter   -- no fabric LL
    0,                    // [4] AllReduce       -- no fabric LL
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- no fabric LL
  },
  // ddaLL128Max: no fabric LL128 on gfx950.
  .ddaLL128Max = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather       -- no fabric LL128
    0,                    // [3] ReduceScatter   -- no fabric LL128
    0,                    // [4] AllReduce       -- no fabric LL128
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- no fabric LL128
  },
  // ddaVmmMax: DDA IPC cap per collective (gfx950 uses IPC, not fabric VMM).
  .ddaVmmMax = {
    256ULL*1024,          // [0] Broadcast      -- 8-rank IPC one-shot; measured ahead of Ring to here
    0,                    // [1] Reduce          -- not used
    64ULL*1024*1024,      // [2] AllGather
    128ULL*1024*1024,     // [3] ReduceScatter
    128ULL*1024*1024,     // [4] AllReduce
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    4ULL*1024*1024,       // [8] AlltoAll
  },
  // ddaVmmMaxR2: not used on gfx950 (no R2 DDA path).
  .ddaVmmMaxR2 = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather       -- not used
    0,                    // [3] ReduceScatter   -- not used
    0,                    // [4] AllReduce       -- not used
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- not used
  },
  // ddaVmmMaxGraph: not used on gfx950.
  .ddaVmmMaxGraph = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather       -- not used
    0,                    // [3] ReduceScatter   -- not used
    0,                    // [4] AllReduce       -- not used
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- not used
  },
  // ceNonRegMin: lower bound for CE non-registered window. 0 = no lower bound.
  .ceNonRegMin = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather       -- not used
    0,                    // [3] ReduceScatter   -- not used
    0,                    // [4] AllReduce       -- not used
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- not used
  },
  // ceNonRegMax: upper bound for CE non-registered (2-shot) window. 0 = disabled.
  .ceNonRegMax = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather       -- 0 = disabled
    0,                    // [3] ReduceScatter   -- not used
    256ULL*1024*1024,     // [4] AllReduce
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- not used
  },
  // ceRegMin: registered CE lower bound per collective. 0 = no lower bound.
  // Independent of ceNonRegMin (the non-registered / staging path).
  .ceRegMin = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather
    0,                    // [3] ReduceScatter   -- not used
    0,                    // [4] AllReduce
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- not used
  },
  // ceRegMax: registered CE upper bound per collective. kThreshUnlimited = no cap
  // (CE fires for any size when CTAPolicy_ZERO and ceAvailable). 0 = disabled.
  .ceRegMax = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather       -- not yet measured
    0,                    // [3] ReduceScatter   -- not used
    256ULL*1024*1024,     // [4] AllReduce
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- not yet measured
  },
  // symMaxR2: kThreshUnlimited = symk not suppressed by size on gfx950.
  .symMaxR2 = {
    kThreshUnlimited,     // [0] Broadcast      -- not used
    kThreshUnlimited,     // [1] Reduce          -- not used
    kThreshUnlimited,     // [2] AllGather
    kThreshUnlimited,     // [3] ReduceScatter
    kThreshUnlimited,     // [4] AllReduce
    kThreshUnlimited,     // [5] SendRecv        -- not used
    kThreshUnlimited,     // [6] Send            -- not used
    kThreshUnlimited,     // [7] Recv            -- not used
    kThreshUnlimited,     // [8] AlltoAll        -- not used
  },
  .symMaxR2Graph = {
    kThreshUnlimited,     // [0] Broadcast      -- not used
    kThreshUnlimited,     // [1] Reduce          -- not used
    kThreshUnlimited,     // [2] AllGather
    kThreshUnlimited,     // [3] ReduceScatter
    kThreshUnlimited,     // [4] AllReduce
    kThreshUnlimited,     // [5] SendRecv        -- not used
    kThreshUnlimited,     // [6] Send            -- not used
    kThreshUnlimited,     // [7] Recv            -- not used
    kThreshUnlimited,     // [8] AlltoAll        -- not used
  },
  // symMinR2: 0 = no lower-bound suppression on gfx950.
  .symMinR2 = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather
    0,                    // [3] ReduceScatter
    0,                    // [4] AllReduce
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- not used
  },
  .arTreeMaxPerRankMultiNode = 4ULL*1024*1024,  // Tree/LL128 beats Ring/LL128 1.1-1.3x to 32 MiB per node (8 GPUs)
  .forceCeScratch = true,
  .bcRingLLMaxBytes = 0,
  .bcRingLL128MaxBytes = 0,
  // 4 KiB x nChannels x (nRanks - 1)^2, up to 16 MiB total. Fit on 2- to 8-rank single-node SPX comms (one rank per
  // GPU), each rank count at its default ring channel count; other channel counts are unmeasured. It follows the
  // measured LL / Simple crossover at every rank count and past 16 MiB Simple wins. Accepted: at 7 ranks the
  // ceiling keeps LL at 1152K, where Simple measured slightly faster.
  .bcSingleNodeRingLLBaseBytes = 4096,
  .bcSingleNodeRingLLChannelPowHalves = 2,
  .bcSingleNodeRingLLHopPowHalves = 4,
  .bcSingleNodeRingLLCapBytes = 16ULL*1024*1024,
  .ddaIpcBankedScratch = true,
  // ddaIpcGeom: Broadcast, AllGather and ReduceScatter grids measured at 8 ranks; the other sizes and
  // collectives keep the default grid.
  .ddaIpcGeom = {
    {{1ULL*1024, 1, 128}, {64ULL*1024, 0, 0}, {256ULL*1024, 8, 512}},  // [0] Broadcast
    {},  // [1] Reduce
    {{32ULL*1024, 0, 0}, {64ULL*1024, 4, 128}, {128ULL*1024, 8, 128}},  // [2] AllGather
    {{32ULL*1024, 0, 0}, {64ULL*1024, 2, 256}, {128ULL*1024, 4, 256}, {256ULL*1024, 8, 256},
     {512ULL*1024, 16, 256}},  // [3] ReduceScatter
    {},  // [4] AllReduce
    {},  // [5] SendRecv
    {},  // [6] Send
    {},  // [7] Recv
    {},  // [8] AlltoAll
  },
  // DDA IPC tree AllReduce up to 4 MiB is one kernel: it copies its own input, no copy before the launch.
  .ddaArTreeKernelCopyMaxBytes = 4ULL*1024*1024,
};

// gfx942: DDA-IPC cap is 8 MiB for AR/AG/RS, 4 MiB for AlltoAll and 256 KiB for Broadcast. No fabric LL/LL128.
static const rcclArchThresholds rcclArchThresholds_gfx942 = {
  // ddaLLMax: no fabric LL on gfx942.
  .ddaLLMax = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather       -- no fabric LL
    0,                    // [3] ReduceScatter   -- no fabric LL
    0,                    // [4] AllReduce       -- no fabric LL
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- no fabric LL
  },
  // ddaLL128Max: no fabric LL128 on gfx942.
  .ddaLL128Max = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather       -- no fabric LL128
    0,                    // [3] ReduceScatter   -- no fabric LL128
    0,                    // [4] AllReduce       -- no fabric LL128
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- no fabric LL128
  },
  // ddaVmmMax: DDA IPC cap per collective (gfx942 uses IPC, not fabric VMM).
  .ddaVmmMax = {
    256ULL*1024,          // [0] Broadcast      -- 8-rank IPC one-shot; measured ahead of Ring to here
    0,                    // [1] Reduce          -- not used
    8ULL*1024*1024,       // [2] AllGather
    8ULL*1024*1024,       // [3] ReduceScatter
    8ULL*1024*1024,       // [4] AllReduce
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    4ULL*1024*1024,       // [8] AlltoAll
  },
  // ddaVmmMaxR2: not used on gfx942 (no R2 DDA path).
  .ddaVmmMaxR2 = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather       -- not used
    0,                    // [3] ReduceScatter   -- not used
    0,                    // [4] AllReduce       -- not used
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- not used
  },
  // ddaVmmMaxGraph: not used on gfx942.
  .ddaVmmMaxGraph = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather       -- not used
    0,                    // [3] ReduceScatter   -- not used
    0,                    // [4] AllReduce       -- not used
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- not used
  },
  // ceNonRegMin: lower bound for CE non-registered window. 0 = no lower bound.
  .ceNonRegMin = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather       -- not used
    0,                    // [3] ReduceScatter   -- not used
    0,                    // [4] AllReduce       -- not used
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- not used
  },
  // ceNonRegMax: upper bound for CE non-registered (2-shot) window. 0 = disabled.
  .ceNonRegMax = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather       -- 0 = disabled
    0,                    // [3] ReduceScatter   -- not used
    256ULL*1024*1024,     // [4] AllReduce
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- not used
  },
  // ceRegMin: registered CE lower bound per collective. 0 = no lower bound.
  // Independent of ceNonRegMin (the non-registered / staging path).
  .ceRegMin = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather
    0,                    // [3] ReduceScatter   -- not used
    0,                    // [4] AllReduce
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- not used
  },
  // ceRegMax: registered CE upper bound per collective. kThreshUnlimited = no cap
  // (CE fires for any size when CTAPolicy_ZERO and ceAvailable). 0 = disabled.
  .ceRegMax = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather       -- not yet measured
    0,                    // [3] ReduceScatter   -- not used
    256ULL*1024*1024,     // [4] AllReduce
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- not yet measured
  },
  // symMaxR2: kThreshUnlimited = symk not suppressed by size on gfx942.
  .symMaxR2 = {
    kThreshUnlimited,     // [0] Broadcast      -- not used
    kThreshUnlimited,     // [1] Reduce          -- not used
    kThreshUnlimited,     // [2] AllGather
    kThreshUnlimited,     // [3] ReduceScatter
    kThreshUnlimited,     // [4] AllReduce
    kThreshUnlimited,     // [5] SendRecv        -- not used
    kThreshUnlimited,     // [6] Send            -- not used
    kThreshUnlimited,     // [7] Recv            -- not used
    kThreshUnlimited,     // [8] AlltoAll        -- not used
  },
  .symMaxR2Graph = {
    kThreshUnlimited,     // [0] Broadcast      -- not used
    kThreshUnlimited,     // [1] Reduce          -- not used
    kThreshUnlimited,     // [2] AllGather
    kThreshUnlimited,     // [3] ReduceScatter
    kThreshUnlimited,     // [4] AllReduce
    kThreshUnlimited,     // [5] SendRecv        -- not used
    kThreshUnlimited,     // [6] Send            -- not used
    kThreshUnlimited,     // [7] Recv            -- not used
    kThreshUnlimited,     // [8] AlltoAll        -- not used
  },  
  // symMinR2: 0 = no lower-bound suppression on gfx942.
  .symMinR2 = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather
    0,                    // [3] ReduceScatter
    0,                    // [4] AllReduce
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- not used
  },
  .forceCeScratch = true,
  .bcRingLLMaxBytes = 0,
  .bcRingLL128MaxBytes = 0,
  // 768 B x (nChannels x (nRanks - 1))^1.5, up to 5 MiB total. Fit on 2- to 8-rank single-node SPX comms (one rank
  // per GPU), each rank count at its default ring channel count; other channel counts are unmeasured. It keeps every
  // power-of-two size where LL wins at 2, 4 and 8 ranks and none where it loses; at 3 and 5 to 7 ranks it stays
  // below the sizes where the model already picks LL. Past 5 MiB Simple wins.
  .bcSingleNodeRingLLBaseBytes = 768,
  .bcSingleNodeRingLLChannelPowHalves = 3,
  .bcSingleNodeRingLLHopPowHalves = 3,
  .bcSingleNodeRingLLCapBytes = 5ULL*1024*1024,
  .ddaIpcBankedScratch = true,
  // ddaIpcGeom: Broadcast, AllGather and ReduceScatter grids measured at 8 ranks; the other sizes and
  // collectives keep the default grid.
  .ddaIpcGeom = {
    {{64ULL*1024, 0, 0}, {256ULL*1024, 8, 512}},  // [0] Broadcast
    {},  // [1] Reduce
    {{32ULL*1024, 0, 0}, {64ULL*1024, 8, 64}, {128ULL*1024, 8, 128}},  // [2] AllGather
    {{32ULL*1024, 0, 0}, {64ULL*1024, 2, 256}, {128ULL*1024, 4, 256}, {256ULL*1024, 8, 256},
     {512ULL*1024, 16, 128}},  // [3] ReduceScatter
    {},  // [4] AllReduce
    {},  // [5] SendRecv
    {},  // [6] Send
    {},  // [7] Recv
    {},  // [8] AlltoAll
  },
  // DDA IPC tree AllReduce up to 4 MiB is one kernel: it copies its own input, no copy before the launch.
  .ddaArTreeKernelCopyMaxBytes = 4ULL*1024*1024,
};

// gfx120x (Navi4, PCIe, no XGMI): single-node 8-rank DDA-IPC thresholds tuned on 8x gfx1201.
// IPC Simple caps sit at the measured crossovers with Ring (BC 8 KiB, AG/RS 1 MiB, A2A 32 MiB); AllReduce takes the
// store-only two-shot from 32 KiB to 16 MiB.
// Non-DDA entries (CE, symk, Broadcast Ring LL) match the pre-table (nullptr) defaults.
static const rcclArchThresholds rcclArchThresholds_gfx120x = {
  // ddaLLMax: no fabric LL on gfx120x.
  .ddaLLMax = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather       -- no fabric LL
    0,                    // [3] ReduceScatter   -- no fabric LL
    0,                    // [4] AllReduce       -- no fabric LL
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- no fabric LL
  },
  // ddaLL128Max: no fabric LL128 on gfx120x.
  .ddaLL128Max = {
    0,                    // [0] Broadcast      -- not used
    0,                    // [1] Reduce          -- not used
    0,                    // [2] AllGather       -- no fabric LL128
    0,                    // [3] ReduceScatter   -- no fabric LL128
    0,                    // [4] AllReduce       -- no fabric LL128
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    0,                    // [8] AlltoAll        -- no fabric LL128
  },
  // ddaVmmMax: DDA IPC Simple cap per collective (gfx120x uses IPC, not fabric VMM).
  .ddaVmmMax = {
    8ULL*1024,            // [0] Broadcast      -- 8-rank IPC one-shot; Ring wins from 16-32 KiB
    0,                    // [1] Reduce          -- not used
    1ULL*1024*1024,       // [2] AllGather       -- 1.1x Ring at 1 MiB; ties at 2-4 MiB
    1ULL*1024*1024,       // [3] ReduceScatter   -- 1.16x Ring at 1 MiB; ties at 2-4 MiB
    16ULL*1024*1024,      // [4] AllReduce       -- store-only two-shot from 32 KiB beats Ring to 16 MiB
    0,                    // [5] SendRecv        -- not used
    0,                    // [6] Send            -- not used
    0,                    // [7] Recv            -- not used
    32ULL*1024*1024,      // [8] AlltoAll        -- 1.13-3x P2P/Ring to 32 MiB, the largest size measured
  },
  // ddaVmmMaxR2: not used on gfx120x (no R2 DDA path).
  .ddaVmmMaxR2 = {
    0, 0, 0, 0, 0, 0, 0, 0, 0,
  },
  // ddaVmmMaxGraph: not used on gfx120x.
  .ddaVmmMaxGraph = {
    0, 0, 0, 0, 0, 0, 0, 0, 0,
  },
  // CE windows disabled on gfx120x (matches pre-table nullptr behavior).
  .ceNonRegMin = {
    0, 0, 0, 0, 0, 0, 0, 0, 0,
  },
  .ceNonRegMax = {
    0, 0, 0, 0, 0, 0, 0, 0, 0,
  },
  .ceRegMin = {
    0, 0, 0, 0, 0, 0, 0, 0, 0,
  },
  .ceRegMax = {
    0, 0, 0, 0, 0, 0, 0, 0, 0,
  },
  // symMaxR2 / symMaxR2Graph: kThreshUnlimited = symk not suppressed by size on gfx120x.
  .symMaxR2 = {
    kThreshUnlimited, kThreshUnlimited, kThreshUnlimited,
    kThreshUnlimited, kThreshUnlimited, kThreshUnlimited,
    kThreshUnlimited, kThreshUnlimited, kThreshUnlimited,
  },
  .symMaxR2Graph = {
    kThreshUnlimited, kThreshUnlimited, kThreshUnlimited,
    kThreshUnlimited, kThreshUnlimited, kThreshUnlimited,
    kThreshUnlimited, kThreshUnlimited, kThreshUnlimited,
  },
  .symMinR2 = {
    0, 0, 0, 0, 0, 0, 0, 0, 0,
  },
  .forceCeScratch = true,
  .bcRingLLMaxBytes = 0,
  .bcRingLL128MaxBytes = 0,
  .bcSingleNodeRingLLBaseBytes = 0,
  .bcSingleNodeRingLLChannelPowHalves = 0,
  .bcSingleNodeRingLLHopPowHalves = 0,
  .bcSingleNodeRingLLCapBytes = 0,
  // Banked scratch measured 1.27-1.40x faster than unbanked across AR, RS, AG and A2A on gfx1201.
  .ddaIpcBankedScratch = true,
  .ddaIpcGeom = {},
  // The tree runs only above 256 KiB where the store-only two-shot does not apply.
  .ddaArTreeKernelCopyMaxBytes = 4ULL*1024*1024,
  // Store-only two-shot from 32 KiB: the one-shot and tree tiers load from peers, and concurrent peer loads over PCIe
  // run several times slower than peer stores below a few MiB. One block per 64 KiB up to 8 blocks was fastest.
  .ddaArIpcPushMinBytes = 32ULL*1024,
  .ddaArIpcPushBlockBytes = 64ULL*1024,
  .ddaArIpcPushMaxBlocks = 8,
};

bool rcclWindowFits(size_t totalBytes, size_t minBytes, size_t maxBytes) {
  if (maxBytes != 0 && minBytes > maxBytes) {
    static bool warned = false;
    if (!warned) {
      warned = true;
      WARN("rcclWindowFits: min (%zu) > max (%zu); path silently disabled", minBytes, maxBytes);
    }
  }
  return maxBytes > 0 && totalBytes >= minBytes && totalBytes <= maxBytes;
}

const rcclArchThresholds* rcclGetArchThresholds(const char* gcn, rcclTuningPartition partition) {
  if (gcn == nullptr) return nullptr;
  if (IsArchMatch(gcn, "gfx1250")) {
    return partition == RCCL_TUNING_PARTITION_DPX ? &rcclArchThresholds_gfx1250_dpx : &rcclArchThresholds_gfx1250;
  }
  if (IsArchMatch(gcn, "gfx950")) return &rcclArchThresholds_gfx950;
  if (IsArchMatch(gcn, "gfx942")) return &rcclArchThresholds_gfx942;
  if (IsArchMatch(gcn, "gfx120")) return &rcclArchThresholds_gfx120x;
  return nullptr;
}
