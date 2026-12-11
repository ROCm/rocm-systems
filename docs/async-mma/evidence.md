# Evidence, its limits, and what to do next

Companion to the proposal (`README.md`). It lists every number worth quoting, the reasons some numbers are weaker than they look, the measurements still owed, and how to rerun everything. Tables and scripts are in `data/`.

## 1. Numbers we trust

### Plan replay with and without helpers (RDNA4 gfx1201)

The same binary, one CCD, median of 3 runs, outputs bit-identical to develop.

| Workload | no plans | plans, 0 helpers | plans, 4 helpers |
|---|---:|---:|---:|
| bf16gemm 1024* | 0.323 s | 0.316 s | 0.261 s |
| triton_gemm 512* | 0.181 s | 0.165 s | 0.149 s |
| triton_persist 1024 | 2.028 s | 2.022 s | 1.981 s |
| softmax 4096 (no WMMA) | 3.786 s | — | 3.802 s (+0.4%) |

\*Shorter than 0.5 s: read these as a direction, not a precise ratio.

These are the only workloads measured in all three configurations. The middle column is replay alone, with every step running on the issuer.

### 39-workload campaign (host B, 1 CU, 8 cores on one L3, 3 interleaved rounds)

This compares 0 helpers against 4 helpers on the same binary. **With 0 helpers, plans are also turned off**, so each ratio mixes the plan's gain with the helpers' gain. Selected workloads longer than 0.9 s; the full table is `data/campaign.tsv`.

| Workload | Arch | 0 helpers | 4 helpers | Ratio |
|---|---|---:|---:|---:|
| tensile mxfp8_subtile 4096³ | CDNA4 | 10.76 s | 3.70 s | 2.91× |
| aten mm_fp32 1536 | CDNA4 | 1.77 s | 0.90 s | 1.96× |
| scaled_mm_fp8 2048 | CDNA4 | 0.99 s | 0.56 s | 1.76× |
| blas sgemm 1536 | CDNA4 | 1.79 s | 1.09 s | 1.65× |
| tensile bf16_streamk 4096³ | CDNA4 | 15.44 s | 9.59 s | 1.61× |
| scaled_mm_fp8 2048 | RDNA4 | 1.69 s | 1.20 s | 1.40× |
| triton_extra matmul 4096×4096×2048 | RDNA4 | 11.06 s | 8.35 s | 1.32× |
| mm_bf16 2048 | CDNA4 | 1.29 s | 0.99 s | 1.31× |
| aiter flash_attn_prefill s2048 | CDNA4 | 5.10 s | 3.96 s | 1.29× |
| deepseek mlp_w1 m64 | CDNA4 | 7.49 s | 5.95 s | 1.26× |
| simple-gemm fp16 | RDNA4 | 10.20 s | 8.67 s | 1.18× |
| aiter flash_attn_decode | RDNA4 | 23.19 s | 22.13 s | 1.05× |
| triton persistent 1024×4096×4096 | CDNA4 | 8.79 s | 8.96 s | 0.98× |
| gpt_oss attention causal 1024 | CDNA4 | 8.18 s | 8.19 s | 1.00× |
| triton softmax 4096×2048 (no MMA) | CDNA4 | 1.57 s | 1.60 s | 0.98× |

**Pool counters on the instrumented workloads:**
- 99.86% of claims found a warm helper
- 0 helper sleeps
- 82% of joins found the job already done
- no drains of any kind

## 2. Why some numbers are weaker than they look

1. **The campaign's 0-helper column also turns plans off.** It credits plan replay, the wait-mask fixes and the LDS step to the helpers. Only the three RDNA4 workloads above separate the two.
2. **Most gains exceed what offload alone could deliver.** 24 of 29 charted workloads beat their offload ceiling (`census.md` §4). For example, mxfp8 4096³ measured 2.91× against a 1.28× ceiling, and sgemm measured 1.65× against 1.07×. Pure offload can't do that. The issuer-side savings (replay, wait-mask prefilter, LDS step) can.
3. **Early numbers came from runs too short to measure.** Synthetic acc8 took 0.009 s, mxfp8 256×512 0.09 s, hk16x32 0.096 s (±50% noise), and each launch has a fixed cost of about 3 ms. Treat anything shorter than 0.5 s from before Nov 25 as a direction only.
4. **`spun%` counts events, not time.** `Helper::wait()` adds one per call that finished in the spin loop. Several kernels were labelled "drain-bound" at 26–41% spun, but on a profile the issuer thread was VMEM 37%, ALU 17%, wait-check 11%, and MFMA handlers 2%. The wave-yield and job-deck work in `tried.md` was built to fix a problem that wasn't there.
5. **Develop has moved since `94d09323ed5`:**
   - The FP-environment switch is gone (#15975). It was 51.7% of the emulation thread on RDNA4 flash-decode.
   - RDNA matrix SIMD (#16851) and scale-factor SIMD (#16762) landed, shrinking MMA time.
   - The rj-arith migration (#15371) moved every eligible matrix handler back to the issuer: their error state belongs to that thread.
   - The presets give the idle helper cores to CU dispatch (#16471, #16614). That gained 1.14× on gfx950 and 1.11× on gfx1250 across CI.

   Every ratio here needs re-measuring on current develop.
6. **Kernels without MMAs got slower.** CDNA4 softmax ran at 0.98× with helpers enabled. A 20-workload corpus sweep showed 1.7–8.5% slowdowns on kernels with no MMA at all, with 0 builds, 0 drains and 0 helper sleeps. The cause has not been found. The sweep itself died after 20 of 200 workloads.
7. **Hosts don't compare.** Host A is shared and has 8 CCDs. Host B is quiet and has 2 CCXs. The helper pool depends on placement. Only ratios measured on the same host mean anything.

## 3. What to do next, in order

1. **Run CDNA4 with plans on and 0 helpers** (`RJ_MMA_PLAN_INLINE=1`) on the campaign workloads. That separates the plan's gain from the helpers' gain. No code change is needed.
2. **Rebase onto current develop.** Then check that helper errors still land in the thread-local sink with the #15371 handlers, under TSan and the bit-exact suites.
3. **Compare helpers against more dispatch workers at the same core count.** For example, 8 dispatch + 6 helpers against 14 dispatch, on the same CI workloads #16471 used. That is the bar develop now sets.
4. **Find the cause of the slowdown on kernels without MMAs** before anything else is enabled by default.
5. **Add a time counter next to `wait_spun`** (an rdtsc delta around the spin), then reclassify which workloads wait on helpers and which are issuer-bound.
6. **Count plans per CU over the whole corpus** before letting plans start at non-MMA block starts (`census.md` §6).
7. Then, in any order:
   - waits per chain member instead of per job
   - per-accumulator helper queues across the loop branch (the missing piece of cross-block jobs)
   - letting a consumer follow its MMA onto the helper (attention)
   - splitting an MMA into a product job plus an ordered add

## 4. Reproducing

### Knobs (plans and replay)

| Knob | Default | Effect |
|---|---|---|
| `RJ_MMA_PLAN=0` | on | no plans; per-MMA lookahead only |
| `RJ_MMA_PLAN_INLINE=1` | off | replay plans with every step on the issuer (0 helpers) |
| `RJ_MMA_PLAN_ALU=0` | on | send arithmetic through normal issue |
| `RJ_MMA_PLAN_CHAIN=0` | on | no chaining; one MMA per job |
| `RJ_MMA_PLAN_SNAPSHOT=0` | on | WAR waits for the job instead of copying |
| `RJ_MMA_BATCH_PACK=<n>`, `RJ_MMA_BATCH_MIN_CHAINS=<n>` | 4 / 9 (light: 8 / 4) | packing limits |
| `RJ_MMA_MIN_JOB_WEIGHT=<n>` | 0 | reject blocks lighter than *n* tenths of a µs |
| `RJ_MMA_CROSS_BLOCK=1`, `RJ_MMA_TAIL_SNAPSHOT=1` | off | jobs outlive their block (quarantined) |
| `RJ_ASYNC_STATS=1` | off | print `RJ_PLAN` and `RJ_POOL` counters |

Pool knobs are listed in `helpers.md`.

### Data and scripts (`data/`)

| File | What |
|---|---|
| `campaign.tsv` | the 39-workload 0-vs-4-helper campaign |
| `plan_stats.tsv` | per-workload plan counters: builds, accepts, offloads, chained, issuer MMA, alu, wait, ordinary |
| `ideal.tsv`, `ideal-8f98f8b.tsv` | per-workload offload ceilings from uProf |
| `sweep.tsv` | the partial corpus sweep (20 of 200), including the slowdowns on kernels with no MMAs |
| `uprof/{buckets,ideal}.py` | bucket uProf samples by subsystem; compute ceilings |
| `trace-census/{analyze,analyze_extra}.py`, `cases.tsv` | dispatch-tax and superblock analysis |
| `chain_census.py` | which instructions read MMA results |
| `walls.py`, `blocks.py`, `kinds-cur.json` | which instructions end a block or close chains |
| `harness/async_ceiling.hip` | synthetic gfx950 MXFP4 kernel, one block of 16 MFMAs, acc*N* independent chains. Use `ACE_REUSE>=256` to amortise the fixed cost per launch. |
| `harness/async_diag.hip` | diagnostic modes: operand type, WAR, gaps (VALU/LDS/barrier), epilogue length |


The run drivers (uProf collection, the A/B and campaign drivers) depend on a local workload corpus and build layout, so they aren't included. The workloads themselves come from the rocjitsu study corpus (Triton, Tensile, hipBLASLt, aiter and BLAS cases).

**Measurement rules learned the hard way:**
- Compare against the preset's engine and dispatch counts, not a 1-engine build: 1-engine baselines run 3.5–4.5× slower and make helpers look good.
- Pin the issuer and its helpers to one L3.
- Never give a helper the issuer's core.
- Interleave A/B runs.
- Prefer runs of 1–15 s.
- Check output hashes on every run.
