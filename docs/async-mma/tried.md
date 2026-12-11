# What was tried

Companion to the proposal (`README.md`). Everything that was built or measured during the async-MMA work, with its status. All of it is bit-exact unless the entry says otherwise.

**Status:**

| Tag | Meaning |
|---|---|
| **in stack** | on the shared branch |
| **measured** | A/B'd with output hashes checked |
| **dropped** | built, measured, removed |
| **quarantined** | built, but a review found defects; don't reuse as is |
| **unverified** | numbers were reported once and never reproduced |
| **not built** | designed only |

## Plan compilation and replay

| What | Result | Status |
|---|---|---|
| Build a straight-line block into a cached `Step[]` plan and replay it | Beat the per-MMA lookahead window by 1.26× on hk16x32. With 0 helpers, 2–9% faster than normal issue on RDNA4 GEMMs. | in stack |
| Plan cache of 4,096 plans per CU | Never missed. Real kernels build 2–20 plans per CU. | in stack |
| Longest plan: 32 → 64 → 240 instructions | 32 cut real epilogue blocks; 240 covers every K-loop seen | in stack |
| Remember rejected ranges per wave | 25× fewer plan lookups on DeepSeek FP8 | in stack |
| Profitability: at least 2 chains *live at once*, instead of at least 2 chains | A dependent 8+8 split had been accepted with no parallelism | in stack |
| Plan jobs (up to 64) decoupled from physical helper slots (7) | Fixed the 8th chain evicting the oldest in the middle of a block | in stack |
| Accept one chain plus enough issuer work | Covers RDNA4 blocks with one WMMA chain and many LDS loads | in stack |
| Build plans on a background thread | — | not built |

## Instruction admission

| What | Result | Status |
|---|---|---|
| Allowlist of about 40 opcode prefixes | Blocks ended at `ds_write`, `s_add m0`, `v_pk_*`, `v_exp`, …; Tensile blocks averaged 5.6 MFMA | replaced |
| Denylist: every `S_`/`V_` op is arithmetic unless denied | The first version let through `s_store`, `s_buffer_atomic` and `*saveexec*`; fixed | in stack |
| LDS accesses and waits don't close chains | Removed the main reason blocks fragmented | in stack |
| CDNA4 F64, F32, BF16 16×16×16 / 32×32×8, I8, and all 28 `V_SMFMAC_*` | bf16_streamk, sgemm, dgemm and mm_fp32 can plan at all; before, bf16_streamk built 0 plans | in stack |
| Run LDS accesses directly from the plan (`StepKind::Lds`) | 1.06–1.09× on CDNA4, on top of the wait-mask fix | dropped from this stack: it depends on the LDS fast path (#14817, closed) |

## Write-after-read

| What | Result | Status |
|---|---|---|
| Copy overwritten factors at handoff instead of waiting | 1.52× against 1.47× with waits (5 KB per block) | in stack |
| Swap register-file pointers instead of copying | It would slow every access, and it breaks on partial 16-bit writes and partial EXEC | dropped |
| Compile-time renaming of WAR loads into scratch VGPRs | Replaces copies with redirected loads; needs the LDS fast path for LDS loads | dropped from this stack |
| Copy-buffer deduplication, with slots computed at build time | Snapshot bytes 26 MB → 4 MB | unverified |
| A runtime register-to-thread table with two versions per register | — | not built (only the per-job copy was built) |

## Helper pool

See `helpers.md` for the design. Experiments:

| What | Result | Status |
|---|---|---|
| Idle spin 512 → 65,536 pauses | Fixed inverted scaling; going 8k → 64k cut wake-ups 99.9% with no time change | in stack |
| Helpers and dispatch workers pinned per L3 domain | 8 dispatchers + 6 helpers: 0.76–0.87× → 1.10–1.16× | in stack |
| Reclaim this wave's and sibling waves' finished jobs when the pool is full | Before, 67–89% of MFMAs still ran on the issuer | in stack |
| Fixes for a helper asleep after finishing, and stale slot mapping | Both found by review and reproduced in tests | in stack |
| Borrow idle dispatch cores (`RJ_MMA_BORROW`) | About 5% slower until "issue synchronously when the budget is full" was added; collapses beyond 3–4 helpers on 8 cores | in stack, off by default |
| Count engine threads only while they run | 2.5–3× slower: engines sleeping at the epoch barrier lost their core | dropped |
| Per-CU claim cap computed once per quantum | 4-WG mxfp8 512×512: 0.6× → 1.08× | in stack |

## Scheduling across blocks and waves

| What | Result | Status |
|---|---|---|
| **Jobs that outlive their block** (`RJ_MMA_CROSS_BLOCK`) | A net loss: acc8 1.78× against 2.07×, Tensile 1.04× against 1.30×. The cause was not the accumulator dependency. A wave parked at `s_barrier` kept its finished helpers claimed, so other waves ran inline (89% inline on Tensile). Also, an entry wait recorded by *physical* slot could land on a newer job. | quarantined, off by default |
| Per-accumulator helper queues (iteration k+1 queued behind k on the same helper) | Planned as the fix for the above, never built | not built |
| **Wave yield when a wave waits on an MMA** (Stage 1) | Works mechanically (spins 400k → 1k), but CDNA4 FP16 GEMMs got slower: tutorial-matmul 4.72 → 5.20 s, 6 of 6 runs. RDNA4 small GEMMs gained (hgemm 0.274 → 0.253 s). **One wrong result in about 25 runs, never explained.** | quarantined |
| Mid-block yield with a resume cursor (Stage 2) | Slightly worse than Stage 1 | quarantined, unverified |
| Lock-free job deck, CU work-stealing | Reported mxfp8 1.31×, triton_gemm_512 0.96× | quarantined, unverified |
| **Wave strand**: one helper runs a wave's whole non-memory block tail, consumers included | hk16x32 1.077× (14 of 14 outputs equal); 2-wave mxfp8 0.965×; CDNA4 Triton GEMMs never formed a strand (their blocks end in `ds_read`, and the LDS path touches CU state) | measured, narrow, not in stack |
| Wave-major stagger after a barrier | Lost on 6 of 7 workloads | dropped |

## Elsewhere

| What | Result | Status |
|---|---|---|
| Offload memory instructions (in #11767) | 20% slower dispatch, removed | dropped |
| Wait-check scoreboard prefilter, 256-bit then 512-bit | Isolated with helpers on: sgemm-1536 1.43×, mm_fp32 1.33×, bf16_streamk 1.23× (CDNA4 AccVGPRs had missed the prefilter). Never measured with 0 helpers. | in stack |
