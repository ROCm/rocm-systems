# Studies behind the design

Companion to the proposal (`README.md`). Each study below answered one design question. For each we give what was measured, how, and what it changed. Scripts and tables are in `data/`.

Two hosts were used:
- **A**: Threadripper PRO 9985WX, 64 cores, 8 CCDs, shared with other users
- **B**: Ryzen 9 9950X, 16 cores, 2 CCXs, quiet

Ratios measured on one host don't transfer to the other: the helper pool is sensitive to CCD placement.

---

## 1. Dispatch tax and block shape

**Question.** How much of each instruction's cost is the issue path itself? And is hot code long and repetitive enough to compile once and replay?

**How.** Two env-gated probes were added to the CU issue path, on develop `503cfce96a8`. Each ran over 61 workloads on 4 architectures (host A):
- **`RJ_ISSUE_TIMING=1`** brackets `issue_instruction_impl` with `rdtsc`, splitting its time into fetch/decode, pre, exec and post.
- **`RJ_TRACE_CENSUS`** records dynamic *superblocks*: runs of issued instructions ending at a taken branch or the end of the program, keyed by the starting PC. This one ran with 1 CU thread, so every block start is a real one.

**Dispatch tax** is a lower bound: fetch/decode + pre for every instruction, plus post for non-memory instructions. Medians:

| Arch | Cells | Cycles/insn | Tax |
|---|---:|---:|---:|
| RDNA3 gfx1100 | 7 | 2,532 | 13.7% |
| RDNA4 gfx1201 | 18 | 2,112 | 16.0% |
| CDNA4 gfx950 | 18 | 1,484 | 25.3% |
| CDNA5 gfx1250 | 18 | 961 | 36.1% |

The cheaper an instruction is to emulate, the larger the tax's share. Every SIMD fast path that lands makes replay worth more.

**Block shape** (medians over 61 cells):
- About 38 distinct block starts per kernel. **One start covers 50% of executed instructions**, and 13 cover 99%.
- A block averages 157 instructions, weighted by executed instructions.
- 52% of executed instructions are in blocks longer than 128 instructions.
- The most common successor is taken 96.6% of the time.
- Blocks end at `s_branch` (22%), `s_cbranch_execz` (18%), `s_cbranch_scc0`/`scc1` (28%) and `s_endpgm` (15%).
- Inside blocks: VALU 44.5%, SALU 25.4%, waits 10%, LDS 6.7%, VMEM 4.7%, MMA 0.8%.

**Decoded-instruction cache.** The existing cache is 256 direct-mapped slots, so it covers 1 KiB of code.
- 2.1% of lookups miss, and about 91% of misses are conflicts.
- On large kernels the miss rate reaches 22% (CDNA4 flash-attention prefill).
- Each eviction deletes a heap `Instruction`.

**What it changed.** This is the case for building a plan once per block and replaying it. It is also why a plan owns its decoded instructions instead of borrowing them from that cache.

## 2. Who reads MMA results

**Question.** Inside a loop, which instructions read an MMA's result? Could they follow the MMA onto a helper?

**How.** `data/chain_census.py` tracks pending matrix results per block over disassembly. It was run on:
- 140 Tensile gfx1250 code objects
- Triton and HipKittens test kernels for gfx950 and gfx942

**Result.**
- **Tensile GEMM inner loops (dense, sparse and MX): almost no instruction reads a matrix result inside the loop.** Accumulators are read once per tile, in the epilogue.
- **Triton flash attention (CDNA4): 300 of 392 loop instructions depend on MMA results.** These are accvgpr reads, scale multiplies, `v_cndmask`, `max3`, `permlane32_swap`, `exp`, conversions, and the `ds_write` of P. Only cross-lane ops and LDS stores break the dependency.
- **DeepSeek FP8 GEMM (gfx1250): one WMMA per iteration**, starting from a zeroed accumulator, then 4 `v_pk_mul` and 4 `v_pk_fma` on its result. A block has a single MMA, so the plan rejects it.

**What it changed.** It is why only MMAs leave program order: for GEMMs, a consumer waiting on the issuer costs nothing. It also marks attention as the workload where consumers would have to follow their MMA.

## 3. What ends a block

**Question.** In real matrix loops, which instructions end a plan or close a chain?

**How.** `data/walls.py` reads the generated instruction-kind table (`data/kinds-cur.json`) and loop disassembly, then reports which instructions end the block or close chains.

**Result (current policy).**
- In the Triton attention and GEMM K-loops, the only instructions that end a block are `s_barrier`, the loop branch, and (RDNA4 `_attn_fwd`) two writes to special SGPRs.
- VMEM is the only instruction that closes chains.
- Admitting more instructions buys nothing for:
  - gfx950 `_attn_fwd` (64 MFMA per loop)
  - `_fwd_kernel_splitK` (24 MFMA in 442 instructions, with 9 barriers or branches)
  - `grouped_matmul` (8 MFMA in 93 instructions, with 8 barriers)
  - `matmul_kernel_persistent` (4 MFMA in 235 instructions, with 18 VMEM)
- An earlier allowlist policy ended blocks at `ds_write`, `s_add m0`, `v_accvgpr_*`, `v_pk_*`, `v_exp` and `v_perm_b32`. Tensile blocks then averaged 5.6 MFMA, and 25 of 80 plans were rejected.

**What it changed.** It led to replacing the allowlist with a denylist, and making LDS accesses and waits non-walls. After that, the remaining limits were VMEM walls and barriers, not instruction coverage.

## 4. How much offload could ever buy

**Question.** For each workload, what is the best speedup offload could give if MMA time vanished completely?

**How.** AMD uProf, time-based sampling at 1 ms, over 39 workloads on a build without plans. Time is attributed **on the emulation thread only**, because the application thread spends about 48% of samples spinning in `BusyWaitSignal::WaitRelaxed`. With 1 CU and 0 helpers that thread is the critical path, so if MMA work is a share *f* of it, the ceiling is `1/(1−f)`.

| Workload | MMA share *f* | Ceiling |
|---|---:|---:|
| ace:acc8 (synthetic) | 46.8% | 1.88× |
| mma:hk16x32 | 24.0% | 1.32× |
| tensile mxfp8_subtile 4096³ | 21.6% | 1.28× |
| deepseek fp8, MLP, tutorial-matmul, mm_bf16 | 10–11% | 1.12× |
| bf16_streamk, addmm_gelu, scaled_mm_fp8 | 7.6–8.7% | 1.08–1.09× |
| sgemm/mm_fp32, attention, hgemm | 6–7% | 1.06–1.07× |
| persistent matmul, gpt_oss attention, softmax | 1–3% | 1.01–1.03× |

**Results.**
- **Only two workloads have real offload headroom.** Earlier estimates (3.0× on deepseek MLP, 2.55× on mxfp8) predate the scale-factor SIMD work (#16762), which removed most of the MMA time.
- **The largest single cost found was not MMA at all.** It was the floating-point environment switch on RDNA4: 51.7% of the emulation thread on flash-decode. #15975 has since removed it.
- **VALU is now the bottleneck:** 48% on simple_gemm_fp16 and 33% on the DeepSeek MLP, 3–8× the matrix share.

**What it changed.** Most measured gains exceed these ceilings (see `evidence.md`). So the gain comes from the plan's issue savings, not from offload.

## 5. Which workloads were never tried

**Question.** How much of the available workload set has the async work been measured on?

**Result.**
- There are 317 study workloads across RDNA4 and CDNA4, not counting liger. 14 RDNA4 and 22 CDNA4 workloads contain matrix instructions.
- The evaluation ran 9 RDNA4 and 6 CDNA4 workloads.
- The untested RDNA4 workloads with the most headroom, measured after the WMMA SIMD work (#16460):

| Workload | WMMA share | Ceiling |
|---|---:|---:|
| tutorial-matmul 4096×4096×2048 | 42.1% | 1.73× |
| hipBLASLt bf16 2048 | 38.0% | 1.61× |
| addmm-gelu bf16 2048 | 37.0% | 1.59× |
| simple-gemm-fp16 | 28.9% | 1.41× |

- No sparse (`V_SWMMAC_*`) workload has been measured. The same goes for llama.cpp, the only real F16-accumulate and INT8 WMMA user.

## 6. Missing: how many plans a CU builds

Today a plan can only start at an MMA. That gives 2–20 plans per CU, and there has never been a capacity miss in the 4,096-entry cache. Letting plans start at any hot block start (the trace-cache idea) breaks that assumption: section 1 saw up to 353 block starts in one kernel.

**Before changing where plans may start,** count plans per CU over the full workload set with a count-only probe.
