# Helper pool design

Companion to the proposal (`README.md`). This file covers how a job built by the plan reaches a helper thread, runs, and is joined. The code is `vm/amdgpu/matrix_coexecution.h` (`Helper`, `SharedPool`) and `vm/amdgpu/mma_plan.h` (`PendingJobs`).

## Lifetime

- **One pool per VM, shared by all CUs and GPUs.** The pool is created lazily by the first eligible instruction (`ExecutionResources::pool()`), and holds up to 128 helpers.
- **Helpers are persistent threads.** They run in the default host floating-point environment, the same as the issuer.
- **After `fork()`, the child runs synchronously.** `pthread_atfork` sets `helpers_disabled`, so a fork child never touches inherited helper threads.

## Placement

At pool creation, `CacheDomains::detect()` groups the allowed CPUs by L3, using `/sys/.../cache/index3/id`. Helpers are then split evenly across L3 domains, starting with the domain of the thread that created the pool, and each helper is pinned to its domain's CPUs.

Each domain has its own cache-line-aligned free bitmap (`Shard`, at most 64 helpers). Claims and releases inside one domain never touch another domain's cache lines.

The reason is data movement. A helper reads the factors and writes the accumulators of the issuer's register file. Across a CCD boundary every one of those cache lines crosses the fabric.

## States

`Helper::state_` is a single atomic:

| State | Meaning | Who leaves it |
|---|---|---|
| `kIdle` | no job; spinning | issuer `submit()` → `kBusy`; helper after its spin budget → `kIdleSleeping` |
| `kIdleSleeping` | no job; blocked in `atomic::wait` | issuer `submit()` → `kBusy`, plus `notify_one` |
| `kBusy` | running a job | helper when done → `kIdle` |
| `kBusyWaiting` | running; issuer blocked waiting for it | helper when done → `kIdle`, plus `notify_one` |
| `kStop` | shutting down | — |

**Handoff:**
1. `submit()` copies up to 8 `Instruction*` and their snapshot pointers into the helper.
2. It does one `exchange(kBusy)`.
3. Only if the old state was `kIdleSleeping` does it call `notify_one()`.

So a warm handoff costs two stores and one atomic exchange, with no system call.

**Completion:**
- `ready()` is true in `kIdle` *or* `kIdleSleeping`. A helper that finished and then fell asleep counts as done; an earlier version missed this.
- `wait()` returns immediately if the helper is ready.
- Otherwise it spins `completion_spin_count()` pauses (4,096), then moves `kBusy → kBusyWaiting` and blocks.

**Helper loop:** in `kIdle`, the helper spins `idle_spin_count()` pauses, then moves to `kIdleSleeping` and blocks. In `kBusy` it runs:
1. It runs the members in order, binding a thread-local `HelperErrorSink` and the member's `MatrixInputSnapshot` before each one.
2. It stops at the first member that reports an error; later members depend on it.
3. It moves back to `kIdle`.

| Spin | Default | Override |
|---|---|---|
| idle, dedicated helpers | 65,536 pauses | `RJ_MMA_IDLE_SPIN`, `RJ_MMA_SPIN` |
| idle, borrowed core | 1,024 pauses | same |
| completion wait (issuer) | 4,096 pauses | `RJ_MMA_SPIN` |

The idle spin is long on purpose. It has to cover the gap between one wave's blocks (memory steps, other waves on the CU). Otherwise every handoff pays a futex wake. The original 512 pauses lasted only about 7.7 µs on Zen 5, so helpers slept between blocks: 2–3 futex calls per offload.

## Claiming a helper

`SharedPool::try_claim(cap, local_only)` gives up rather than block:

1. Find the issuer's current domain (`sched_getcpu`).
2. Try a **warm** helper in the local domain first. Each shard keeps an `awake_mask` of helpers that are still spinning.
3. If there's none, take any free local helper, provided the number of awake helpers is below the cap.
4. If the plan is *light* (`Plan::local_only`, average MMA ≤ 0.4 µs), stop here. A light MMA never pays a cross-CCD handoff.
5. Otherwise, try warm helpers in other domains, then any free helper.

Each shard gets at most two compare-and-swap attempts. The starting bit is a hash of the issuer thread's id, so one issuer tends to reuse the same, still-warm helper.

**When no helper is free,** `PendingJobs::submit()` tries, in order:
1. join this wave's jobs whose helpers have finished, then claim again
2. reclaim finished jobs of sibling waves on the same CU (`PlanCache::reap_finished_except`), then claim again
3. only if `RJ_MMA_BOUNDED_WAIT=1`, wait for this wave's oldest job
4. run the job's members on the issuer

A plan's jobs (at most 64) are bound to physical slots only when they are handed off. `slot_of_job_` records the binding for the current block, and joining a job clears its entry, so a later wait never lands on a newer job that reused the slot.

## Core budget

There are two modes.

**Dedicated** (`async_helper_threads` in the config). Helpers are their own reservation, on top of engines and dispatch workers. Claims are unlimited.

**Borrowed** (`RJ_MMA_BORROW=1`, or `=<n>`):
- The budget is the process's allowed CPUs (or *n*).
- Engine threads and one host thread are reserved permanently: `reserved = engines + 1`. Engines sleep at the epoch barrier, but they must get a core the moment they wake. Counting only running engines made runs 2.5–3× slower.
- Each command processor publishes how many dispatch workers its current quantum uses, in its own cache line (`ScopedOccupancyShard`).
- `borrow_cap()` is computed once per quantum: budget − reserved − occupied. It is 0 when the host is full, or when it would allow fewer than 0.5 helpers per active CU. A cap of 0 means the issuer runs everything synchronously.

## Registers and errors

- **Register allocation.** Before a wave's first handoff, all of its lazily allocated VGPR storage is allocated, AccVGPRs included. Otherwise the issuer could allocate storage while a helper writes the same registers.
- **Errors.** Each helper error goes to its own thread-local sink, never to the wave's error fields, which belong to the issuer. At the join, the first failure is recorded with the failing member's mnemonic and guest PC. The wave reports it as if ordinary issue had failed at that instruction.

## What we measured

- **The handoff is warm almost always.** Across the instrumented runs: 99.86% of claims warm, 0 helper sleeps, 82% of joins found the job already done.
- **Spin length.** Raising the idle spin from 512 pauses fixed inverted scaling: acc16 with 7 helpers went from 33–56 ms to a steady 27 ms. Going from 8k to 64k pauses removed 99.9% of wake-ups but changed time by less than 2%.
- **Placement.** With all helpers on the issuer's CCD, acc16 with 5 helpers took 20.4 ms, against 36.5 ms synchronous. Spread across two CCDs, it varied between 20 and 37 ms.
- **Pinning dispatch workers** to the same L3 domains as helpers took 8 dispatchers + 6 helpers from 0.76–0.87× to 1.10–1.16×.
- **Oversubscription is a cliff:**
  - A helper sharing a core with its issuer: about 100× slower.
  - One engine, seven helpers and the host on 8 cores: about 10× slower.
  - Five helpers on 8 cores (1 CU): 5.4 s → 12.6 s.
  - 8 dispatchers + 8 helpers borrowing on 16 cores: 777 futex wake-ups, 0.85–0.98×.
- **Adding helpers didn't help on CDNA4 GEMMs.** At 4 helpers, each helper spent 90–94% of its time idle, and 2, 3 or 4 helpers gave the same time. The issuer was the bottleneck.

**A note on the pool counters:** `RJ_POOL ... wait(spun=…)` counts *calls* that ended in the spin loop. It is not a share of time. Several earlier conclusions used it as time; see `evidence.md`.

## Knobs

| Knob | Effect |
|---|---|
| `RJ_MMA_BORROW=1\|<n>` | borrow idle host threads instead of a dedicated reservation |
| `RJ_MMA_LOCAL_ONLY=0\|1` | force cross-domain fallback, or forbid it, for all plans |
| `RJ_MMA_IDLE_SPIN`, `RJ_MMA_SPIN` | spin lengths, in pauses |
| `RJ_MMA_BOUNDED_WAIT=1` | when the pool is full, wait for this wave's oldest job instead of running inline |
| `RJ_ASYNC_STATS=1` | print `RJ_POOL` and `RJ_PLAN` counters at exit |
