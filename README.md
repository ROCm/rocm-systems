https://gist.github.com/yashjha123/b195fdbe6174c4be01b473171bbfab34

# MMA offload, decided once per block

> **More detail** lives on branch `users/shared/async-mma-plan-stack` under `docs/async-mma/`:
>
> ```
> docs/async-mma/
> ├── helpers.md     helper pool design: states, handoff, claims, CCD placement, core budget
> ├── census.md      the studies behind the design: dispatch tax, MMA consumers, block ends, offload ceilings
> ├── evidence.md    numbers we trust, why some are weaker, next steps, knobs, data
> ├── tried.md       everything built or measured, with status
> └── data/          tables, analysis scripts, harness kernels
> ```
>
> Earlier figures and measurements come from `users/yashjha123/rdna4-stacked-async-mma` and `users/yashjha123/async-mma-scratch-rename`. Those branches also carry the LDS and vector-memory fast-path work, which is not part of this stack.

## Background

**How a wave runs.** Each CU is simulated by one host thread, the *issuer*. Every instruction goes through the same issue path: fetch, decode, debugger/plugin/trap checks, the memory-wait scoreboard check, then the handler. Memory is functional, so a load's data is in its registers by the time the load finishes issuing. The fixed part of that path costs the same for every instruction. A 61-kernel census measured it at 14% (RDNA3) to 36% (CDNA5) of simulated-instruction time.

**What hot matrix code looks like.** A GEMM spends its time in a K-loop. Each iteration loads slices of A and B and runs MMAs, `D = A × B + C`. C and D are the same *accumulator* registers; A and B are the *factors*. The loop body is straight-line code of about 150 instructions. Different MMAs usually update different accumulators (really, a census found 0 WAW hazards), and nothing in the loop reads an accumulator until after the loop.

**What an MMA costs.** rj-arith matrix handlers run on the issuer. An RDNA4 WMMA takes 0.2–0.4 µs, a CDNA4 FP16 MFMA about 0.9 µs, and a CDNA4 scaled FP8/FP4 MFMA about 3.7 µs. While a handler runs, the wave's independent LDS reads and address arithmetic wait.

**What exists today** (`docs/async-instructions.md`, `docs/mma-admission.md`). At each MMA, the issuer looks up to 8 instructions ahead. If it finds independent work, it hands that one MMA to a *helper* thread, and a register scoreboard makes later instructions wait for it. Matrix handlers take raw pointers to their register operands, so a helper computes directly in the wave's registers.

## Problem

The loop body is identical on every iteration, but every instruction pays the issue path every time. The current offload pays a handoff (about 1 µs warm) and its bookkeeping once per MMA, and the overlap it can find is limited to 8 instructions.

## Mechanism

The first time ordinary issue reaches an MMA, rocjitsu decodes forward from it and builds a *plan* for the straight-line block that starts there. A plan is one step per instruction, and each step records three things: what kind of step it is, which helper job it belongs to (if any), and which jobs must finish before it runs. The plan is cached per CU, and every later arrival at that MMA replays the steps instead of issuing.

All of this rests on one restriction: **only MMAs leave program order, and only MMAs ever run on a helper.** An MMA that depends on an earlier MMA through the same accumulator can join that MMA's chain (§3). Any *non-MMA* instruction that depends on an MMA stays on the issuer, in program order, and waits for that MMA's job before it runs. Examples are S5 below, an `accvgpr_read`, or a scaling multiply. So a dependent instruction never moves; the issuer stops there. The rest of this section follows from that.

### Example

```
S0  v_mfma  v[32:35], v[0:1], v[8:9],   v[32:35]   ; acc v[32:35] += v[0:1] × v[8:9]
S1  v_mfma  v[36:39], v[2:3], v[8:9],   v[36:39]   ; acc v[36:39] += v[2:3] × v[8:9]
S2  v_mfma  v[32:35], v[4:5], v[10:11], v[32:35]   ; acc v[32:35] += v[4:5] × v[10:11]
S3  ds_read_b64  v[0:1], v22                       ; next A into v[0:1]
S4  v_add_u32    v22, 0x200, v22                   ; next LDS address
S5  v_add_f32    v40, v32, v36                     ; reads both accumulators
```

![The S0–S5 block compiled into two helper jobs and three issuer steps](async-mma-2pager-fig1.png)

### 1. What goes into a block, and what ends it

Building walks forward from the MMA, one instruction at a time. It stops at the first instruction for which any of the following is true:

- **It transfers control.** That means any branch, call, `s_endpgm`, or `s_barrier`. Because none of these can appear inside a plan, the recorded order is the only order the block can run in.
- **It writes EXEC,** or it is `s_wait_idle`.
- **It has state the plan can't see.** That is anything outside the arithmetic, LDS, vector-memory, wait and no-op classes: MODE and HW-register writes, VGPR-MSB changes, cache control, DPP (it narrows the wave's write mask while a helper may be reading), GDS. It also covers a write to any scalar register other than an ordinary SGPR, VCC or M0.
- **Its registers can't be pinned down.** It fails to decode, or one of its VGPR operands falls outside the wave's allocated range.
- **The block is already 240 instructions long.**

Vector memory (`buffer_load`, `global_load`, stores) does **not** end the block. It stays in the plan as an ordinary issued instruction, but it closes chains (§3).

### 2. Why no use-def graph is needed

For each instruction, building computes two 512-bit sets over VGPR 0–255 and AccVGPR 256–511: the registers it reads and the registers it writes. Three things keep that to a single question per instruction.

- **Issuer steps never need ordering against each other.** They run in program order on one thread, exactly as under normal issue.
- **Loads finish at issue.** No step ever waits for memory from another step.
- **Helpers only touch VGPRs.** An MMA is offloaded only if all its operands are VGPRs or AccVGPRs, or inline constants for C or the scales. A helper never reads SGPRs, EXEC or memory, so scalar and memory state never needs tracking.

So the build keeps only a list of **live chains**: chains already started that nothing has waited for yet. Each chain keeps the union of its members' read and write sets. For each new instruction, the question is: **which live chains does it overlap?** An overlap is a write against a read or a write, in either direction. Two reads of the same register are not a conflict, which is why S0 and S1 can share v[8:9]. When a step waits for a chain, the chain leaves the list, so the state is never larger than the number of chains in flight.

### 3. Chains

**What a chain is.** A chain is up to 8 MMAs that one helper runs back to back, in program order. The whole chain is handed off in a single call at its first MMA (its *head*), with pointers to every member.

**Why chains.** The accumulator dependency, where S2 reads what S0 wrote, then lives inside one helper thread, which runs them in order. The issuer never waits on it, and no lock or signal is needed between S0 and S2. One handoff now carries several MMAs instead of one. The accumulation order is unchanged, so the floating-point result is bit-identical.

**When an MMA extends a chain.** All four conditions must hold:

1. It overlaps **exactly one** live chain. In practice that is the chain's accumulator.
2. That chain is still **open** (see below).
3. The chain has **fewer than 8** members.
4. It is **hoistable to the head**. Because it will run as part of the handoff at the head, nothing between the head and this MMA may touch its registers or be a wall. Steps of its own chain don't count. Also, no other chain running across that range may overlap it.

S2 passes all four: its only conflict is job 1's v[32:35], and nothing between S0 and S2 touches v[4:5], v[10:11] or v[32:35].

Otherwise the MMA waits for every live chain it overlaps and becomes the head of a new chain. That happens, for example, when it overlaps no chain (S1), overlaps two chains, or reads a factor that a `ds_read` loaded after the head.

**What closes a chain.**

- **A wall:** any issuer step that goes through ordinary issue and could stall, fault or be retried. That means VMEM and scalar memory loads and stores, and anything else that isn't arithmetic, a wait or LDS. A retry re-runs the block from that instruction, so an accumulate a helper had already done after it would run twice. A wall therefore closes every live chain to new members. They keep running, and later MMAs on the same accumulator start a new chain. LDS accesses and `s_waitcnt` can't fault, so they are not walls.
- **8 members.**
- **A wait:** any later step that reads the chain's results or writes its registers waits for it. That ends the chain.
- **The end of the block.**

### 4. Write-after-read on factors

S3 overwrites v[0:1], which job 1 still reads as S0's A factor. A normal scoreboard would make S3 wait for job 1. The plan treats this case specially when **all** of these hold:

- the step doesn't read or write anything the chain writes
- every register it overwrites is an A, B or scale factor of some member
- none of those registers is an accumulator input or a sparse index

When they hold, the step needs no wait. The member's whole operand is marked for a copy, and the build drops those registers from the chain's read set, so later overwrites don't conflict either. The copy is taken when the job is handed off, so the job sees exactly the values that existed at its head. One copy per job always suffices, because condition 4 of §3 guarantees every member's inputs already exist at the head.
### 5. Writing results in place

Every instruction that touches a job's written registers waits for that job (§2), and factors that get overwritten are copied (§4). So while a job runs, it is the only thing reading or writing those registers. The helper writes results straight into the wave's VGPR file, and the wait has nothing to copy back. Before a wave's first handoff, all of its VGPR storage is allocated, so the issuer never allocates registers while a helper is reading them.

### 6. Deciding whether to offload

Each MMA has a weight: its approximate cost in tenths of a microsecond. A block is accepted if either:

- at least two chains are live at the same step, or
- a single chain with at least 2 members or a weight of at least 0.8 µs overlaps, between its head and its first wait, any of: 2 memory or LDS steps; 1 memory step plus 4 ALU steps; or 8 ALU steps.

Otherwise the block is rejected and runs through normal issue. The wave remembers the rejected range, so later MMAs inside it don't trigger another build.

**Packing.** Independent chains that are first waited on at the same step can share one job, which cuts handoffs. A job holds up to 8 MMAs in light blocks (≤ 0.4 µs per MMA, typically RDNA4 WMMA) and up to 4 in heavy ones.

### 7. Replay

| Step kind | What replay does |
|---|---|
| Offload (head of a job) | Claim a helper, copy the marked factors, hand over pointers to every member. If no helper is free, run the members on the issuer. |
| Chained | Advance the PC; the helper runs it. |
| Alu, issuer MMA | Run the handler directly. |
| Wait (`s_waitcnt`) | If nothing is outstanding, advance; otherwise treat as Ordinary. |
| Ordinary (memory, LDS) | Normal issue. If it stalls, faults or redirects the PC, wait for all jobs and leave the plan. |

Before every step, replay waits for exactly the jobs in that step's mask. The memory-wait check still runs, using a register mask precomputed at build time. At the end of the plan the issuer waits for all remaining jobs. A helper failure is reported at the failing member's own PC.

Replay is skipped when a debugger, an observer or a non-async plugin is attached, or when the wave has VSKIP set or traps enabled. A plan is rebuilt if its code bytes change. Helpers are persistent threads that spin before they sleep. A handoff is an atomic state change with no system call; across 34 instrumented runs, 99.86% found a spinning helper.

## Evidence

RDNA4 (gfx1201), one binary, one CCD, median of 3, outputs bit-identical to develop. These were measured on `rdna4-stacked-async-mma` (below), which also carries the LDS fast path and the vmem redesign. They have not been re-measured on the async-only stack.

| Workload | no plans | plans, 0 helpers | plans, 4 helpers |
|---|---:|---:|---:|
| bf16gemm 1024* | 0.323 s | 0.316 s | 0.261 s (1.24×) |
| triton_gemm 512* | 0.181 s | 0.165 s | 0.149 s (1.21×) |
| triton_persist 1024 | 2.028 s | 2.022 s | 1.981 s (1.02×) |

\*Under 0.5 s; the ratio shows direction, not a precise figure.

The middle column is replay with every step on the issuer. Helpers add the overlap. triton_persist's MMAs sit right before the loop branch, so there is no issuer work to overlap with them. CDNA4 hasn't been measured with these three columns.

## Limits and next

- **VMEM between MFMAs.** Walls close chains after about one MFMA each.
- **The loop branch.** It ends the plan, and every job is waited for there.
- **Consumers stay on the issuer.** GEMM loops have almost none. In a CDNA4 flash-attention loop, 300 of 392 instructions read MMA results, and each one waits for the job.
- **Splitting an MMA** into a product job plus an ordered add of C would break the accumulator chain. It stays bit-identical where the handler rounds the product first.

## Branches

All work is pushed and noted on these branches, shared for further investigation:

| Branch | What it is |
|---|---|
| `users/shared/async-mma-plan-stack` | **The async-MMA-only stack** this document describes: 25 code commits plus this note, on develop `94d09323ed5`. It contains the plan builder, replay, helper pool, RDNA4 support, wait masks, and the CDNA4 matrix unlocks. It drops the LDS fast path (#14817), the vmem redesign (#16607–#16612) and the work that never merged. |
| `users/yashjha123/rdna4-stacked-async-mma` | The 81-commit stack the measurements above came from (async MMA on top of the LDS fast path and vmem work), ending at `8f98f8b681e`. |
| `users/yashjha123/async-mma-scratch-rename` | The same stack plus `c3fe4004a48`: `StepKind::Lds`, compile-time scratch-VGPR renaming for WAR loads, and the CDNA4 unlocks. |

Knobs on the async-only stack: `RJ_MMA_PLAN=0` turns plans off, `RJ_MMA_PLAN_INLINE=1` replays plans with no helpers, `RJ_MMA_PLAN_SNAPSHOT=0` turns factor WARs back into waits, `RJ_MMA_PLAN_CHAIN=0` turns off chaining, and `RJ_ASYNC_STATS=1` prints the `RJ_PLAN` counters.


####

# ROCm Systems

Welcome to the ROCm Systems super-repo. This repository consolidates multiple ROCm systems projects into a single repository to streamline development, CI, and integration. The first set of projects focuses on requirements for building PyTorch.

# Super-repo Status and CI Health

This table provides the current status of the migration of specific ROCm systems projects as well as a pointer to their current CI health.

**Key:**
- **Completed**: Fully migrated and integrated. This super-repo should be considered the source of truth for this project. The old repo may still be used for release activities.
- **In Progress**: Ongoing migration, tests, or integration. Please refrain from submitting new pull requests on the individual repo of the project, and develop on the super-repo.
- **Pending**: Not yet started or in the early planning stages. The individual repo should be considered the source of truth for this project.

| Component              | Source of Truth | Migration Status | Component CI Status                   |
|------------------------|-----------------|------------------|---------------------------------------|
| `amdsmi`               | Public          | Completed        | [![AMDSMI CI](https://github.com/ROCm/rocm-systems/actions/workflows/amdsmi-build.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/amdsmi-build.yml) |
| `aqlprofile`           | Public          | Completed        | [![CodeQL](https://github.com/ROCm/rocm-systems/actions/workflows/aqlprofile-codeql.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/aqlprofile-codeql.yml) <br> [![Continuous Integration](https://github.com/ROCm/rocm-systems/actions/workflows/aqlprofile-continuous_integration.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/aqlprofile-continuous_integration.yml) |
| `clr`                  | Public          | Completed         |                                       |
| `hip`                  | Public          | Completed         |                                       |
| `hipfile`              | Public          | Completed         |                                       |
| `hipother`             | Public          | Completed         |                                       |
| `hip-tests`            | Public          | Completed         |                                       |
| `rdc`                  | Public          | Completed        |                                       |
| `rocdbgapi`            | Public          | Completed        | None                                  |
| `rocdecode`            | Public          | Completed        | [![Media Libs CI](https://github.com/ROCm/rocm-systems/actions/workflows/media-libs-ci.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/media-libs-ci.yml) |
| `rocjpeg`              | Public          | Completed        | [![Media Libs CI](https://github.com/ROCm/rocm-systems/actions/workflows/media-libs-ci.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/media-libs-ci.yml) |
| `rocm-core`            | Public          | Completed         |                                       |
| `rocminfo`             | Public          | Completed         |                                       |
| `rocm-smi-lib`         | Public          | Completed         |                                       |
| `rocprofiler`          | Public          | Completed         |                                       |
| `rocprofiler-compute`  | Public          | Completed         | [![Continuous Integration](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-compute-continuous-integration.yml/badge.svg?event=schedule)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-compute-continuous-integration.yml) <br> [![Formatting](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-compute-formatting.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-compute-formatting.yml) <br> [![rhel](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-compute-rhel.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-compute-rhel.yml) <br> [![Sanitizers](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-compute-sanitizers.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-compute-sanitizers.yml) <br> [![ubuntu jammy](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-compute-ubuntu-jammy.yml/badge.svg)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-compute-ubuntu-jammy.yml) |
| `rocprofiler-register` | Public          | Completed         | [![Continuous Integration](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-register-continuous-integration.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-register-continuous-integration.yml) |
| `rocprofiler-sdk`      | Public          | Completed        | [![Code Coverage Integration](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-sdk-code_coverage.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-sdk-code_coverage.yml) <br> [![CodeQL](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-sdk-codeql.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-sdk-codeql.yml) <br> [![Continuous Integration](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-sdk-continuous_integration.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-sdk-continuous_integration.yml) <br> [![Documentation](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-sdk-docs.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-sdk-docs.yml) <br> [![Formatting](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-sdk-formatting.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-sdk-formatting.yml) <br> [![Python Linting](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-sdk-python.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-sdk-python.yml) <br> [![Restrictions](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-sdk-restrictions.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-sdk-restrictions.yml) <br> [![Release Compatibility](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-sdk-rocm_release_compatibility.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-sdk-rocm_release_compatibility.yml) |
| `rocprofiler-systems`  | Public          | Completed         | [![Containers](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-systems-containers.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-systems-containers.yml) <br> [![rocprofiler-systems GHCR Packages for CI Images](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-systems-ghcr.yml/badge.svg)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-systems-ghcr.yml) <br> [![Formatting](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-systems-formatting.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-systems-formatting.yml) <br> [![Python Linting](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-systems-python.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-systems-python.yml) <br> [![RedHat Linux](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-systems-redhat.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-systems-redhat.yml) <br> [![Ubuntu Jammy](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-systems-ubuntu-jammy.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-systems-ubuntu-jammy.yml) <br> [![Ubuntu Noble](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-systems-ubuntu-noble.yml/badge.svg?branch=develop)](https://github.com/ROCm/rocm-systems/actions/workflows/rocprofiler-systems-ubuntu-noble.yml) |
| `rocr-debug-agent`     | Public          | Completed        | None                                  |
| `rocr-runtime`         | Public          | Completed        |                                       |
| `rocshmem`             | Public          | Completed        |                                       |
| `roctracer`            | Public          | Completed        |                                       |


## Tentative migration schedule

| Component              | Tentative Date |
|------------------------|----------------|


*Remaining schedule to be determined.

# TheRock CI Status

Note TheRock CI performs multi-component testing on top of builds leveraging [TheRock](https://github.com/ROCm/TheRock) build system.

[![The Rock CI](https://github.com/ROCm/rocm-systems/actions/workflows/therock-multi-arch-ci.yml/badge.svg?branch%3Adevelop+event%3Apush)](https://github.com/ROCm/rocm-systems/actions/workflows/therock-multi-arch-ci.yml?query=branch%3Adevelop+event%3Apush)

---

## Nomenclature

Project names have been standardized to match the casing and punctuation of released packages. This removes inconsistent camel-casing and underscores used in legacy repositories.

## Structure

The repository is organized as follows:

```
projects/
  amdsmi/
  aqlprofile/
  clr/
  hip/
  hipfile/
  hipother/
  hip-tests/
  rccl/
  rdc/
  rocdbgapi/
  rocdecode/
  rocjpeg/
  rocm-core
  rocminfo/
  rocmsmilib/
  rocprofiler/
  rocprofiler-compute/
  rocprofiler-register/
  rocprofiler-sdk/
  rocprofiler-systems/
  rocr-debug-agent/
  rocrruntime/
  rocshmem/
  roctracer/
```

- Each folder under `projects/` corresponds to a ROCm systems project that was previously maintained in a standalone GitHub repository and released as distinct packages.
- Each folder under `shared/` contains code that existed in its own repository and is used as a dependency by multiple projects, but does not produce its own distinct packages in previous ROCm releases.

## Goals

- Enable unified build and test workflows across ROCm libraries.
- Facilitate shared tooling, CI, and contributor experience.
- Improve integration, visibility, and collaboration across ROCm library teams.

## Getting Started

To begin contributing or building, see the [CONTRIBUTING.md](./CONTRIBUTING.md) guide. It includes setup instructions, sparse-checkout configuration, development workflow, and pull request guidelines.

## License

This super-repo contains multiple subprojects, each of which retains the license under which it was originally published.

📁 Refer to the `LICENSE`, `LICENSE.md`, or `LICENSE.txt` file within each `projects/` or `shared/` directory for specific license terms.
📄 Refer to the header notice in individual files outside `projects/` or `shared/` folders for their specific license terms.

> **Note**: The root of this repository does not define a unified license across all components.

## Questions or Feedback?

- 💬 [Start a discussion](https://github.com/ROCm/rocm-systems/discussions)
- 🐞 [Open an issue](https://github.com/ROCm/rocm-systems/issues)

We're happy to help!
