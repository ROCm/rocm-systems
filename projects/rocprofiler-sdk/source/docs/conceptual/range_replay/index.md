(range-replay-conceptual)=
# Range Replay (Experimental)

[Kernel replay](../kernel_replay/index.md) re-executes a **single dispatch** several times, restoring
device memory between passes so each pass sees identical inputs. That granularity fits a tool that
needs more counters than fit in one pass for one kernel. It does not fit a tool that needs several
passes over a *phase* — a training iteration, a transformer layer, a collective step — because a
phase's kernels feed each other. Re-running one kernel of a phase in isolation measures a kernel
whose inputs the rest of the phase has already changed, so the passes are not comparable to each
other and none of them corresponds to what the phase actually did.

**Range replay** on this line covers a sequence by re-running the application's own code. The
application marks the phase with `sigsetjmp`. After each pass the SDK restores device memory and
the host regions the application registered, then `siglongjmp`s back to that mark. The SDK does not
record or re-submit dispatch packets.

| | Kernel replay | Host range replay |
|---|---|---|
| Unit of repetition | one dispatch | the application's code between begin and end |
| Who drives pass 0 | the SDK | the application |
| Who drives later passes | the SDK, in place | the application, re-entered by `siglongjmp` |
| When later passes run | inside the dispatch, before the application sees it complete | before `end` returns |
| What is restored | that dispatch's device inputs | every GPU agent's tracked device memory, plus registered host memory |

Range replay is **experimental**. The public header is
`rocprofiler-sdk/experimental/range_replay.h`. It shares kernel replay's device-memory snapshot,
its per-agent replay window, and its pass-count and localized-context-toggle semantics, so a tool
that already drives kernel replay reuses most of its pass logic unchanged.

## How a range runs

The essential difference from kernel replay is *when* the SDK gets control. Kernel replay intercepts
a dispatch and expands it into `N` passes before returning. A range has already run by the time the
tool closes it, so the SDK cannot drive its first execution. The application drives every pass, and
the SDK sets up each one:

```text
ROCPROFILER_RANGE_REPLAY_HOST_BEGIN(id)
    sigsetjmp in the application's frame, then rocprofiler_range_replay_begin(id)
    CONFIG callback (ENTER then EXIT)  ->  tool returns the pass count
    fence every GPU queue, snapshot device memory on every agent and the registered host regions

    <the application's code for the range>   ->  PASS 0: the application's own execution,
                                                 forwarded unmodified

rocprofiler_range_replay_end()
    fence every GPU queue
    for pass = 1 .. N-1:
        restore the entry snapshot
        PASS PHASE_ENTER          ->  tool may toggle its contexts for this pass
        siglongjmp to the sigsetjmp; the application runs the range's code again
        (end() is reached again)
        PASS PHASE_EXIT
        ask the tool whether to continue
    CLOSE callback                ->  status, dispatch count, divergence count
```

Because pass 0 is the application's own run, it raises no `PASS` callback: there is nothing for the
tool to configure, since the dispatches have already been submitted by the time the SDK sees them.
A tool that wants pass 0 measured configures its services normally and uses the `PASS` toggles only
to change what is collected on the *re-executed* passes.

The application's code is the program, so copies, memsets, multiple streams and agents, graph
launches, balanced allocations and host calls are all part of every pass. Applications can mark
ranges with the primary function-based ROCTx API (`roctxRangePushA` / `roctxRangePop` /
`roctxTrackHostMemory`), run a range body through `rocprofiler_range_replay_host_run` (no
`sigsetjmp`/`siglongjmp`), or use the optional `#ifdef`-guarded
`ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` macro side option. See
[Host range replay](range_replay_host.md) for the protocols, the application's contract, what is
restored, and what still declines.

## Soundness is checked, not enforced

Replaying a range is only meaningful if re-running it from the restored snapshot reproduces what
the application's own execution did. That holds when the range is **self-contained under the
snapshot's coverage**: everything the range's dispatches read is either captured by the snapshot or
unchanged across passes.

The SDK cannot enforce that property — it would have to constrain the application. So it checks the
conditions it can observe and *declines* a range that fails any of them. A declined range is not
an error: the application's own execution is forwarded unmodified either way, and a decline only
means the extra passes are skipped. The reason reaches the tool as the `CLOSE` callback's `status`.

See [Soundness and declining](range_replay_soundness.md) for the full decision table, the
cross-thread decline channel, and the optional divergence check.

## How it fits together

```text
experimental/range_replay.h           public payload struct, status enum, begin/end
        |
        +-- callback_tracing.cpp      subscription; switches on the allocation tracker
        |
        +-- range_replay/
        |     api.cpp                 begin/end, context validation
        |     range_state.cpp         eligibility bookkeeping, dispatch counting, decline channels
        |     replay_callbacks.cpp    CONFIG / PASS / CLOSE delivery, pass-count decisions
        |     host_replay.cpp         all-agent fence/snapshot/restore, host regions, the pass loop
        |     digest.cpp              region hashing and divergence counting
        |
        +-- hsa/replay_window.cpp     per-agent lock, drains, queue barrier
        +-- hsa/queue.cpp             dispatch counting, foreign-dispatch detection
        +-- hsa/async_copy.cpp        device-write detection
        |
        +-- kernel_replay/            reused unchanged: memory_tracker, memory_snapshot,
                                      local_context
```

`range_state.cpp` and `digest.cpp` are deliberately free of GPU dependencies. The eligibility
decision table and the divergence hashing are the two parts most likely to be wrong in a way that
silently produces misleading measurements, so both are unit tested directly rather than only through
hardware integration tests.

## Carve-outs

Host replay is scoped to what the snapshot can restore correctly.

| Not supported in v1 | Consequence |
|---|---|
| Unified / managed memory, fine-grained memory, VM-mapped allocations | not restored between passes; not detected — see the divergence check |
| Host memory the application did not register | not rewound; a range whose kernels consume values the host recomputed from unregistered state is not a replay candidate |
| Other threads dispatching or copying to a device inside a range | declined (`CONCURRENT_DISPATCH` / `MEMORY_COPY_IN_RANGE`) |
| Device allocations left allocated or freed across a range | declined (`ALLOCATION_CHANGED_IN_RANGE`) |
| Code objects loaded inside a range (lazy module loading, JIT) | warns on a first-pass load and does not rewind that code object's module variables; launch each kernel once before the range |
| Code objects unloaded inside a range (`hipModuleUnload`) | declined (`CODE_OBJECT_CHANGED_IN_RANGE`) |
| Kernels that call `printf` | replayed output is printed again (hostcall `printf`, HIP's default) or lost (`-mprintf-kind=buffered`); see [Soundness and declining](range_replay_soundness.md) |
| Packet re-submit | removed: a range is replayed by re-running the application's host code |

## Multi-GPU and collectives

Multi-GPU ranges — the case that matters for RCCL and MPI, where a range's dispatches on one agent
are causally tied to dispatches and transfers on another — are follow-on work. Two parts of the
existing design already point the right way, and one piece is missing.

What works in favor: snapshots are agent-scoped and the replay lock is per-agent, so per-rank
snapshots *compose*. A collective's kernels write into peer device memory, and those writes land in
the destination rank's own allocations — so if every rank snapshots its own agent and every rank
restores before every pass, the union covers the peer writes too. Nothing about the snapshot needs
to become distributed.

What is missing is agreement. A collective's kernels rendezvous: they spin on flags in peer memory.
If one rank replays a collective and another does not, the replaying rank's kernel waits for a peer
that never arrives. So participating ranks must replay in lockstep — same pass count, entering each
pass together — and, critically, **a range declined on one rank must be abandoned on all of them**.

A tool can arrange the lockstep part with the existing API, because `pass_count_cb` and
`replay_continue_cb` are tool callbacks: it can allreduce the pass count and the continue-decision
inside them. It cannot arrange the abandonment part. Eligibility is not known at `CONFIG` (the range
has not run yet), and by `CLOSE` the passes have already happened. There is no point in the current
API where a tool learns that its range is replayable and can still veto it.

That argues for one addition before the API stabilizes: a **vetoable pre-replay notification**,
delivered from `rocprofiler_range_replay_end()` after eligibility is fully determined — after the
drain and the allocation-stability check — but before the first pass rewinds device memory. A tool
would allreduce the status across the communicator and veto unless every rank is eligible. It is a
small change (the host pass loop already computes everything in that order; the callback slots in
before the restore) and it is the enabler for the entire distributed case, so it is worth
doing deliberately rather than discovering later that the API cannot express it.

Host-side and network state is the harder limit. Intra-node collectives over xGMI are
peer-to-peer device writes, which the snapshot covers. Inter-node collectives involve a host proxy
thread and NIC queue-pair state that no device snapshot rewinds, so those ranges are outside what
this mechanism can reproduce. For GPU-aware MPI the practical guidance is to bracket the *compute*
phases between communication rather than the communication itself — which is also where the
interesting counters are.

## Documentation in this section

- **[Callback API and tool configuration](range_replay_callback_api.md)** — the
  `ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY` domain, its three operations, the payload struct,
  pass-count semantics, the localized context toggles, and how a tool configures range replay.
- **[Soundness and declining](range_replay_soundness.md)** — what makes a range replayable, the
  decline decision table and why each condition is checked, the cross-thread decline channel, and the
  optional divergence check.
- **[Host range replay](range_replay_host.md)** — the paths that re-run the application's own code
  per pass: the primary ROCTx function-call front-end (`roctxRangePushA` / `roctxRangePop` /
  `roctxTrackHostMemory`), callback-driven `rocprofiler_range_replay_host_run`, and the optional
  `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` macro side option, plus registered host memory, the
  application's contract, and the integration tests.
- **[Performance](range_replay_performance.md)** — the cost model, why the fixed window cost is paid
  once per range rather than once per dispatch, how to read the phase timings, and why a declined
  range must never be timed.
