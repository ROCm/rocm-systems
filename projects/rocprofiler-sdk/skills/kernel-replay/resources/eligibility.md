# Is this application safe for kernel replay?

Kernel replay snapshots tracked device memory before a dispatch and restores it between passes. It
can only make passes comparable if the dispatch changes nothing the snapshot does not cover. This
page lists what is covered and how to check a program. Details are in the SDK's
`kernel_replay_memory_snapshot.md` and `using-kernel-replay-rocprofv3.rst`.

## Covered

- Coarse-grained device memory from `hipMalloc` (and `hsa_amd_memory_pool_allocate` in coarse
  pools), for the agent that runs the dispatch. The snapshot covers all of that agent's tracked
  allocations, not only those the kernel reads or writes.
- Module-scope `__device__` and `__constant__` variables exposed as HSA variable symbols.

## Not covered (the dispatch may run once without replay, or run replayed without a restore)

| Feature | What happens | What to do |
| --- | --- | --- |
| `hipMallocManaged`, unified/SVM memory passed to a kernel | The argument guard classifies the pointer as outside the snapshot and runs the dispatch once, unreplayed | Application replay, or allocate with `hipMalloc` for the profiling run |
| `hipMallocAsync`, stream-ordered pools, and anything mapped through `hsa_amd_vmem_map`, passed directly as a kernel argument | Not tracked by the snapshot, but the guard recognizes virtual-memory pointers and runs the dispatch once, unreplayed | Same |
| The same memory reached through a pointer the guard misses (inside a small struct, off the 8-byte scan stride, behind another pointer, or through a global) | Replayed, but writes are not reverted between passes and accumulate silently. Look for pass-to-pass drift and compare the app's output with an unprofiled run | Same |
| Host-pinned or fine-grained memory (`hipHostMalloc`, fine-grained pools) written by the kernel | Excluded from the snapshot; the guard runs the dispatch once if it sees the pointer, otherwise writes accumulate | Same |
| HIP graph launches | Warn once, run un-replayed | Launch the kernels normally for the profiling run |
| Multi-packet or multi-dispatch submissions | Run un-replayed | Same |
| Static or internal device state not exposed as a symbol | Not restored | Application replay |
| Async copies (`hipMemcpyAsync`) on another thread during a dispatch | Not fenced; can change memory mid-window | Serialize copies and kernels while profiling |
| Kernels in inter-process collectives (MPI, RCCL across processes) | Unsafe to replay | Application replay on one rank, or a single-process run |
| Pointers hidden in small aggregates, off-stride pointer fields, indirect pointers | The guard is best effort and can miss them | Verify the app's output matches an unprofiled run |

## Quick source check

```bash
grep -nE 'hipMallocManaged|hipMallocAsync|hipMemPool|hipHostMalloc|hipGraph|hipStreamBeginCapture|MPI_|ncclAllReduce|rcclAllReduce' <sources>
```

A hit does not rule replay out. It means the corresponding dispatches need checking in the analysis
report's findings (dispatches that ran once) and the output comparison below.

## Check that replay did not change the program

If the application prints a result, checksum, or writes an output file:

1. Run it normally and keep the output.
2. Run it under kernel replay.
3. Compare. The last pass is not restored, so the outputs must match. A mismatch means a buffer was
   not restored correctly; do not use the counters.

## Cost

Bytes copied across the host link is about `dispatches x tracked footprint x passes`. A program with
a 1 GB resident footprint and 10,000 replayed dispatches of 5 groups moves tens of terabytes.
Restrict replay to the kernels and iterations you need.
