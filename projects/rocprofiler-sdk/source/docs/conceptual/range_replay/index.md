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
the host regions the application registered, then `siglongjmp`s back to that mark. Recorded
packets are not re-submitted. A range whose tool does not set `host_replay` runs once and closes
with `PACKET_REPLAY_UNSUPPORTED`.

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

## Where to start

**rocprofv3:** {ref}`using-range-replay-rocprofv3`. That page starts from application replay, then
kernel replay, then range replay, with the memory and GPU-execution diagrams and the command lines.

**Custom tools:** {ref}`using-range-replay`.

This page and the ones linked from the bottom are the mechanism: when the recording happens, which
phases are declined, and how host replay jumps. Usability and the application's contract are in the
how-to pages.

## Host replay is the replay

`rocprofiler_range_replay_end` does not re-submit recorded packets. The diagram below is the
recording path this branch no longer replays. Supported replay is host replay: the tool sets
`host_replay`, and the application opens the range with `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN`.
See [Host range replay](range_replay_host.md).

## Record live, then replay

The essential difference from kernel replay is *when* the SDK gets control. Kernel replay intercepts
a dispatch and expands it into `N` passes before returning. A range has already run by the time the
tool closes it, so the SDK cannot drive its first execution — it records it instead:

```text
rocprofiler_range_replay_begin(id)
    CONFIG callback (ENTER then EXIT)  ->  tool returns the pass count for this range

    <the application's dispatches>     ->  recorded from WriteInterceptor; kernarg bytes copied
                                           out; device-memory snapshot taken before the first
                                           one executes.  This is PASS 0 -- the application's
                                           own execution, forwarded unmodified.

rocprofiler_range_replay_end()
    take the per-agent writer lock, drain the agent
    for pass = 1 .. N-1:
        restore the entry snapshot
        PASS PHASE_ENTER          ->  tool may toggle its contexts for this pass
        re-submit the recorded dispatches, serialized
        PASS PHASE_EXIT
        ask the tool whether to continue
    CLOSE callback                ->  status, dispatch count, divergence count
```

Because pass 0 is the application's own run, it raises no `PASS` callback: there is nothing for the
tool to configure, since the dispatches have already been submitted by the time the SDK sees them.
A tool that wants pass 0 measured configures its services normally and uses the `PASS` toggles only
to change what is collected on the *re-executed* passes.

## Host replay (`sigsetjmp` / `siglongjmp`)

Packet replay re-submits the recorded packets and never runs the host code inside the range again,
which is why it declines ranges with copies, several streams, graphs, or host computation that feeds
the kernels. Host replay is the alternate path for those ranges. The tool sets `host_replay` on the
CONFIG record. The application opens the range with `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN`, which
takes a `sigsetjmp` in the caller's frame. `rocprofiler_range_replay_end` then fences every GPU queue,
restores device memory on every GPU agent plus the host regions registered with
`rocprofiler_range_replay_host_track_memory`, and `siglongjmp`s back. The application's own code runs
again for every pass, so copies, memsets, multiple streams, graph launches, balanced allocations and
host calls are all part of each pass.

See [Host range replay](range_replay_host.md) for the protocol, the application's contract, what is
restored, and what still declines.

## Soundness is checked, not enforced

Replaying a range is only meaningful if re-running the recorded dispatches from the restored
snapshot reproduces what the application's own execution did. That holds when the range is
**self-contained under the snapshot's coverage**: everything the recorded dispatches read is either
captured by the snapshot or unchanged across passes.

The SDK cannot enforce that property — it would have to constrain the application. So it checks the
conditions it can observe and *declines* a range that fails any of them. A declined range is not
an error: the application's own execution is forwarded unmodified either way, and a decline only
means the extra passes are skipped. The reason reaches the tool as the `CLOSE` callback's `status`.

See [Soundness and declining](range_replay_soundness.md) for the full decision table, the
cross-thread decline channel, and the optional divergence check.

## Implementation

```text
experimental/range_replay.h           public payload struct, status enum, begin/end
        |
        +-- callback_tracing.cpp      subscription; switches on the allocation tracker
        |
        +-- range_replay/
        |     api.cpp                 begin/end, context validation
        |     range_state.cpp         eligibility bookkeeping, the recorder, decline channels
        |     replay_callbacks.cpp    CONFIG / PASS / CLOSE delivery, pass-count decisions
        |     executor.cpp            snapshot, kernarg staging, the pass loop, restore
        |     host_replay.cpp         host replay: all-agent fence/snapshot/restore, host regions
        |     retained_kernarg.cpp    the kernarg block kept for each agent's next range
        |     digest.cpp              region hashing and divergence counting
        |
        +-- hsa/replay_window.cpp     per-agent lock, drains, ring submit, passthrough gate
        +-- hsa/queue.cpp             recording hook, foreign-dispatch detection
        +-- hsa/async_copy.cpp        device-write detection
        |
        +-- kernel_replay/            reused unchanged: memory_tracker, memory_snapshot,
                                      local_context
```

`range_state.cpp` and `digest.cpp` are deliberately free of GPU dependencies. The eligibility
decision table and the divergence hashing are the two parts most likely to be wrong in a way that
silently produces misleading measurements, so both are unit tested directly rather than only through
hardware integration tests; the executor consumes an already-decided record.

## Carve-outs

Packet range replay is scoped to what the existing snapshot can restore correctly. Host replay
lifts the rows marked *(packet only)*; see [Host range replay](range_replay_host.md).

| Not supported in v1 | Consequence |
|---|---|
| More than one queue or agent per range *(packet only)* | declined (`MULTI_QUEUE` / `MULTI_AGENT`) |
| Unified / managed memory, host memory, fine-grained memory, VM-mapped allocations | not restored between passes; not detected — see the divergence check |
| Host state *(packet only)* | never rewound; a range whose kernels consume values the host recomputed inside it is not a replay candidate |
| HIP graph launches inside a range *(packet only)* | declined (`GRAPH_LAUNCH`) |
| Async copies into device memory inside a range *(packet only)* | declined (`MEMORY_COPY_IN_RANGE`) |
| Code objects loaded inside a range (lazy module loading, JIT) *(packet only)* | declined (`CODE_OBJECT_CHANGED_IN_RANGE`); host replay instead warns on a first-pass load and does not rewind that code object's module variables; launch each kernel once before the range |
| Code objects unloaded inside a range (`hipModuleUnload`) | declined (`CODE_OBJECT_CHANGED_IN_RANGE`) in both packet and host modes |
| Kernels that call `printf` | replayed output is printed again (hostcall `printf`, HIP's default) or lost (`-mprintf-kind=buffered`); see [Soundness and declining](range_replay_soundness.md) |
| Concurrency within a pass | passes are serialized dispatch-by-dispatch, so concurrency-sensitive measurements differ from pass 0 |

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
drain, the allocation-stability check, and kernarg staging — but before the first pass rewinds device
memory. A tool would allreduce the status across the communicator and veto unless every rank is
eligible. It is a small change (the executor already computes everything in that order; the callback
slots in before the pass loop) and it is the enabler for the entire distributed case, so it is worth
doing deliberately rather than discovering later that the API cannot express it.

Host-side and network state is the harder limit. Intra-node collectives over xGMI are
peer-to-peer device writes, which the snapshot covers. Inter-node collectives involve a host proxy
thread and NIC queue-pair state that no device snapshot rewinds, so those ranges are outside what
this mechanism can reproduce. For GPU-aware MPI the practical guidance is to bracket the *compute*
phases between communication rather than the communication itself — which is also where the
interesting counters are.

## Documentation in this section

- **{ref}`using-range-replay-rocprofv3`** — application replay, then range replay: commands,
  diagrams, output, and the host-replay contract.
- **{ref}`using-range-replay`** — subscribing from a custom tool.
- **[Callback API and tool configuration](range_replay_callback_api.md)** — the
  `ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY` domain, its three operations, the payload struct,
  pass-count semantics, the localized context toggles, and how a tool configures range replay.
- **[Soundness and declining](range_replay_soundness.md)** — what makes a range replayable, the
  decline decision table and why each condition is checked, the cross-thread decline channel, the
  kernarg-recycling problem, the interceptor passthrough gate, and the optional divergence check.
- **[Host range replay](range_replay_host.md)** — the `sigsetjmp` / `siglongjmp` path that re-runs
  the application's own code per pass: the begin macro, registered host memory, the application's
  contract, and the time-stepping integration test.
- **[Performance](range_replay_performance.md)** — the two-term cost model, why the fixed window
  cost is paid once per range rather than once per dispatch, what the two nightly perf tests
  measure, and why a declined range must never be timed.
