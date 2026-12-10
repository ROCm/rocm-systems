# Review of PR #17157 (rocshmem-audit-specifiers): WIP notes, do not merge

Branch `users/asojoodi/rocshmem-audit-specifiers-review` = PR HEAD `a7f1acb377` + 6 commits.
Those 6 commits are exactly the GPU-tested variant `edeeebca2d07`, plus the CMake-only depfile fix.
Hardware: MI-class gfx1250-strict (4 GPUs) for correctness and heatmaps. Resource numbers are for gfx950 and gfx1250-strict, `all_backends`.

## 1. Ticket mapping

- **ROCM-35690** (device-bitcode resource usage): addressed by this PR (inlining audit, visibility=hidden, NDEBUG for BC).
- **AIROCSHMEM-594** (IPC `reduce_wg<float,SUM>` exec=0 miscompile on gfx1250): **not fixed by this PR**. The real fix is PR #17722 (open). PR #17157 is tracked as AIROCSHMEM-590.

## 2. Verdict per PR commit

| Commit | Verdict |
|---|---|
| forceinline→inline groups A–D, noinline→inline, dispatch simplification, `ATTR_NO_INLINE` audit | Effective. Mechanical and correct. |
| `4f2e874` AMO helpers noinline | Effective. This is what removes **dynamic stack** on the library path (315 → 0 kernels). |
| `1aadea4` asm→atomics | Correct on gfx942/950/gfx12: cache bits identical. On gfx90a/gfx1100 the store becomes plain and the load uses `glc` instead of `glc slc`. That matches the LLVM memory model but is **untested on MI200/Navi3**. |
| `93d18ef` abort→`__builtin_trap` | **Harmful, drop it** (revert commit on this branch). No measured benefit. It trips AMDGPU's `-amdgpu-inline-max-bb=1100` guard, which inline remarks report misleadingly as "conflicting target features". `rocshmem_ctx_tile_{get,put}_internal` then get outlined, and Tile kernels go 64→128 VGPR, scratch 64→568 B, occupancy 16→8 (gfx1250). Proven by a relink with `-amdgpu-inline-max-bb=3000`, which restores 75 VGPR / 64 B. |
| `a7f1acb` visibility hidden + NDEBUG for BC | Effective. Code object 41.6 MB → 6.6 MB; consumer link time roughly 6 min → 1.5 min. |

**Net effect of the PR as-is on the library path:** a regression, apart from the dynamic stack.

| Library path | gfx950 base → HEAD | gfx1250-strict base → HEAD |
|---|---|---|
| VGPR better / worse | 16 / 20 | 11 / 20 |
| Occupancy better / worse | 2 / 12 | 6 / 19 |
| Σ scratch B/lane | 82,240 → 91,304 | 82,440 → 90,408 |

**Bitcode path (ticket kernels):** large win. Dynamic stack is gone everywhere and putmem goes 120 → 88 on gfx950. There are three regressions, all on gfx950: putmem_wg 84→116, getmem_wg 84→104, barrier_all 64→88.

**Performance base → HEAD (heatmap, gfx1250):** within about ±3%, apart from a few +6% latency outliers.

## 3. Correctness (gfx1250-strict, functional suites)

- **HEAD:** rma, amo, sigops, tiles and device_bitcode PASS. coll FAILS `teamreduction_n3_w1_z64_32768B`.
  - This failure is pre-existing: base hangs 3/3, and HEAD fails 4/4 (hang or data error).
  - exec=0 scanner (wave32): base 37 sites, HEAD 1 site, which is `IPCContext::reduce_wg<float,SUM>`, i.e. AIROCSHMEM-594.
- **Recommended variant (`edeeebca2d07`, this branch):** rma and tiles PASS; all 3×16 heatmap runs validate.
  - amo, sigops and coll were **not run on this exact variant**, but they passed on `cand2` (= this variant + P1, which only touches `copy_bulk`).
- **`cand2` (`504ff8fb3e8c`):** rma, amo, sigops, tiles, coll and device_bitcode all PASS.
  - `teamreduction_n3` passes 6/6, and the exec=0 scan finds 0 sites.
  - This is a codegen side effect of the copy changes, **not** a root-cause fix. Keep #17722.

## 4. Recommended changes (commits on this branch) and measured effect

1. **Revert `93d18ef`** (see above).
2. **`always_inline` on the 22 tile `*_internal` forwarders.** Inlining no longer depends on basic-block-count noise.
3. **`memcpy_wave`/`memcpy_wg`: readfirstlane `dst`/`src`/`size`.** A pre-existing bug: the buffer resource was in VGPRs, so every unrolled buffer access ran a `v_readfirstlane` waterfall. On gfx1250 each one also waited `loadcnt(0)`, fully serializing the 8-way unroll. After the fix, the 8 `buffer_load_b128`s issue in one `s_clause`.
4. **`memcpy_lane` default unroll 8→4.** Fewer registers for per-lane copies; performance neutral.
5. **≥4 GiB guard in `copy_bulk`.** A pre-existing silent-corruption bug: the 32-bit `num_records` truncates. Cost ≤ +2–4 VGPR.
6. **DEPFILE for the bitcode TUs.** Pre-existing stale-bitcode bug. Note that `-MD` is ignored for `--cuda-device-only`, so the patch uses `-Xclang -dependency-file`.

### Library resources

| 323 kernels | gfx950: base / HEAD / **branch** | gfx1250-strict: base / HEAD / **branch** |
|---|---|---|
| Σ VGPR spills | 705 / 837 / **167** | 722 / 721 / **198** |
| Σ scratch B/lane | 82,240 / 91,304 / **60,424** | 82,440 / 90,408 / **59,408** |
| kernels ≥120 VGPR | 117 / 133 / **64** | 107 / 126 / **72** |
| VGPR better/worse vs base | — / 16/20 / **125/14** | — / 11/20 / **144/21** |
| occupancy better/worse vs base | — / 2/12 / **21/1** | — / 6/19 / **44/1** |
| dynamic-stack kernels | 315 / 0 / 0 | 315 / 0 / 0 |

### Bitcode probe, ticket kernels (VGPR / stack B): base | HEAD | branch

| Kernel | gfx950 | gfx1250-strict |
|---|---|---|
| putmem | 120/224 · 88/116 · **85/116** | 88/240 · 88/96 · **88/96** |
| putmem_signal_nbi | 128/288 · 88/100 · **57/100** | 104/304 · 84/96 · **57/96** |
| putmem_wg | 84/256 · 116/116 · **100/116** | 113/256 · 103/96 · **87/96** |
| getmem_wg | 84/256 · 104/64 · **88/64** | 113/256 · 103/64 · **87/64** |
| barrier_all | 64/304 · 88/148 · 88/148 | 84/336 · 86/144 · 86/144 |
| code object | 41.6 MB · 6.6 MB · **5.87 MB** | 49.9 MB · 6.3 MB · **5.87 MB** |

### Heatmap, gfx1250-strict, HEAD → branch (3 iterations)

See `heatmaps/`.

| Test | Peak bandwidth | Area under BW curve |
|---|---|---|
| alltoall, 2 PEs / 4 PEs | +274% / +227% | +231% / +198% |
| wgget w16 z1024 | +142% | +71% |
| wgget w1 z1024 | +148% | +72% |
| waveget w16 z1024 | +57% | +52% |
| waveget w1/w2 z32 | +677% / +648% | +559% / +535% |
| waveput w1/w2 z32 | +69% / +70% | +65% / +66% |
| wgput w16 z1024 | +27% | +1.3% |
| wgput w1 z1024 | +25% | +4.9% |

Lane put/get are within ±5% (noise). Small-message latency is within ±3–4%.

**Caveat, wgput mid-range:** 512 KiB–2 MiB is 8–12% slower than HEAD (disjoint ranges); 128 KiB is +37% and ≥16 MiB is +5–13%. Without the waterfall, wgput reaches a flat ~113 GB/s steady state, whereas HEAD peaks at ~134 GB/s and then decays. The suspected cause is the burst of 8 outstanding system-scope remote stores. A follow-up experiment, "cand3" `bcd9edcb0221` (wave/wg unroll 4), was in progress when access ended: rma and tiles PASS, heatmap not finished.

## 5. Optional / not recommended (in `patches/`)

- **`04-buffer-soffset-uniform-part.patch` (P1):** passes the wave-uniform offset as an SGPR `soffset`.
  - gfx950: putmem_wg 100→84 VGPR. gfx1250: no change. IPC-only: wg 50→34.
  - Costs **2–4 points of wgput bandwidth** on gfx1250, so it is not recommended.
  - Correctness: an earlier draft forgot `soffset` in the `store_buffer` bodies and corrupted data. Fixed in this patch; cand2 passes all suites.
- **`08-link-time-backend-override.patch` (P5):** adds a weak `rocshmem_device_backend_override = -1`; a consumer defines it as 2 (IPC).
  - With the override, the `all_backends` bitcode produces exactly the IPC-only results: putmem 34 VGPR, 0 stack, 1.20 MB code object. Without the override there is no cost.
  - This is the realistic route to the ~30 VGPRs the ROCM-35690 reporter expected.
  - It needs a host-side mismatch check in `rocshmem_hipmodule_init`.
- **Consumer knob:** `-Xoffload-linker -mllvm=-amdgpu-inline-max-bb=3000` at the consumer link.
  - HEAD, gfx1250: kernels ≥120 VGPR 126→58, spills 721→492.
  - Costs about 25% more link time and affects the consumer's own code globally. Document it rather than force it.

## 6. Other follow-ups

- Merge #17722 (the AIROCSHMEM-594 root cause).
- Validate the gfx90a/gfx1100 cache-bit change.
- `resource_usage_compare.sh` measures bitcode without a consumer link, so it shows dynamic stack True in both builds and misses LTO effects. Add a probe-link step (`probe.sh` here).
- The rocshmem-resource-usage skill references a non-existent `resource_call_tree.py`; `calltree.py` here is a replacement.
- Consider a CI guard on library-path VGPR/scratch. The inline-max-bb cliff makes resource usage fragile to unrelated edits.

## Snapshot SHAs (local objects; created with `git stash create`, not on any branch)

| Name | SHA | Content |
|---|---|---|
| base | `b9971b2330ab` | |
| HEAD | `a7f1acb37761` | |
| HEAD+P6 | `2264fc62d2aa` | |
| cand2 | `504ff8fb3e8c` | branch + P1 fixed |
| recommended | `edeeebca2d07` | = this branch minus depfile |
| cand3 | `bcd9edcb0221` | recommended + wave/wg unroll 4 |

The broken-P1 snapshots (`0be39122ddab`, `a7ace5900dae`, `fc55ffaf439c`, `d921431fa5c9`) are invalid; ignore them.
