# ConSan internals

Start with the [ConSan guide](consan.md) for the three-stage workflow, the
[reference](consan-reference.md) for supported profiles, and the
[validation guide](consan-validation.md) for execution and diagnosis evidence.

## Maintainer source map

| Component | Responsibility and source |
| --- | --- |
| Offline preparation | [`code/patch/consan/`](../lib/rocjitsu/src/rocjitsu/code/patch/consan/) qualifies and selects entries, plans probes, and verifies the prepared image. Start with [`input.cpp`](../lib/rocjitsu/src/rocjitsu/code/patch/consan/input.cpp), [`selection.cpp`](../lib/rocjitsu/src/rocjitsu/code/patch/consan/selection.cpp), and [`prepare.cpp`](../lib/rocjitsu/src/rocjitsu/code/patch/consan/prepare.cpp). [`probes.hip`](../lib/rocjitsu/src/rocjitsu/code/patch/consan/probes.hip) records device observations. |
| Execution and capture | [`hooks/consan/`](../lib/rocjitsu/src/rocjitsu/hooks/consan/) matches images, binds launch resources, and saves owned execution snapshots. [`hsa_plugin.cpp`](../lib/rocjitsu/src/rocjitsu/hooks/consan/hsa_plugin.cpp) implements HSA hooks. [`runtime_core.cpp`](../lib/rocjitsu/src/rocjitsu/hooks/consan/runtime_core.cpp) handles dispatch lifecycle and snapshot writing. |
| Shared evidence and offline diagnosis | [`code/consan/`](../lib/rocjitsu/src/rocjitsu/code/consan/) defines [image facts](../lib/rocjitsu/src/rocjitsu/code/consan/image/facts.h), the [producer contract](../lib/rocjitsu/src/rocjitsu/code/consan/contract.h), and the [capture codec](../lib/rocjitsu/src/rocjitsu/code/consan/capture.cpp). [`analysis/`](../lib/rocjitsu/src/rocjitsu/code/consan/analysis/) validates and interprets saved evidence by scope. |

The artifact carries the selected entries and facts needed to bind the exact
original image to its replacement. At launch, the runtime supplies the kernarg
wrapper and storage. The capture carries the owning image facts and an
independent host copy of each saved execution. Once a completed dispatch is
visible and its snapshot is owned by the host, the runtime can reuse report
storage. The capture's execution identity and slot generation distinguish
successive uses. Offline diagnosis uses the saved bytes and their ownership
metadata.

When testing overlap, use the application execution mode and attribute evidence
to each dispatch. Check completion and host visibility before taking each
snapshot, and verify capture ownership across storage reuse. Transport
completion checks establish that observations are available to the host. Guest
LDS ordering requires its own evidence, such as the recorded completion of a
qualified workgroup barrier.

## Extending ConSan

Preparation uses the shared `Instrumentor` and `TrampolineBuilder` with
separately compiled, reusable HIP probe functions. For their entry, callback,
and relocation contracts, see the [DBI design](dbi-design.md).

DBI owns dispatch entry and terminal placement, operand capture, parallel
argument copies, call envelopes, state preservation, resource growth, and emitted
site attribution. The runtime supplies the kernarg wrapper required by the DBI
entry prologue. ConSan owns native LDS qualification, address grouping,
observation fields, and diagnosis. Ordering and loss counters use DBI's
explicit memory-backed wave state and remain in ConSan's report rows. This
storage carries the state between probe invocations.

ConSan's `DeclaredRegisters` policy restores originally declared GPRs that the
probe or call envelope overwrites, including values liveness marks dead. This
reduces preparation's dependence on liveness precision. The policy can require
more registers and save/restore instructions, and larger trampolines can exhaust
branch reach sooner. `LiveRegisters` can need fewer backups by preserving live
values. A preservation-policy change needs an execution test of the resulting
guest state and output.

The callable path uses register backups to preserve guest state. Each selected
kernel needs enumerable register uses, zero-valued VGPR bank selectors at
gfx1250 call sites, a bank-preserving probe body, and enough registers for the
combined probe and preservation plan. Entry stubs and per-site trampolines use
SOPP branches, whose signed 16-bit dword displacement reaches approximately
128 KiB in either direction. Large original text or dense instrumentation can
exceed that reach even within the input size and instruction budgets. Inspect
the preparation report for the affected entries and lowering decisions.
The current path assumes bounded capture, qualified placement, and the
documented MODE restrictions.

Enabling `RJ_BUILD_CONSAN_COMPILER` requires ROCm's `amdclang++` and
`clang-offload-bundler`, including when `BUILD_TESTING=OFF`. CMake compiles the
HIP probe functions and embeds a standalone code object for each supported
target/wave mode. A missing tool is a configuration error for the compiler.
The runtime and analyzer build independently of the device compiler and probe
catalogue.

A new analysis primarily extends compiler facts, probes, and offline diagnosis
together. Define the question, scope, required evidence, and behavior under loss.

- **Compiler** selects operations and lowers probes while preserving guest state
  and executing each original operation once. Reuse the code-object parser, ISA
  decoders and builders, and shared DBI rewriting and relocation.
- **Offline analyzer** validates saved evidence and implements checks, results,
  and rendering. Start from the [LDS analyzer](../lib/rocjitsu/src/rocjitsu/code/consan/analysis/lds_race.cpp)
  or [execution trace analyzer](../lib/rocjitsu/src/rocjitsu/code/consan/analysis/execution_trace.cpp),
  according to the evidence scope.
- **Runtime and capture** reuse artifact matching, launch bindings, owning
  snapshots, and capture writing. Extend these services when the evidence
  requires new host facts, storage, or lifetime tracking.

Evolve the saved contract, codecs, and validators with their producers and
consumers. Update the producer token when the saved byte layouts or their
interpretation become incompatible. Retain coverage and loss in offline results
so callers can interpret findings within the recorded scope.

## Validating extensions

Use focused producer, transport, runtime, and analyzer checks alongside the
[workload qualification controls](consan-validation.md).
The [CTest registrations](../tests/patch/consan/CMakeLists.txt) define coverage by
target, wave mode, and execution environment. For example, the gfx950 transpose
case with partial EXEC and the gfx1250 tensor-load extent control run on the
simulator. The required simulator selection checks for skips. Physical cases
skip when the requested HSA agent is unavailable. Runtime-stage scenarios
remain available with an analyzer-free build.

Barrier tests check publication and reuse independently by removing each
barrier and checking the resulting unordered pair. The
[simulator controls](../tests/patch/consan/bootstrap_sim_test.cpp) delay the
producer and compare synchronized and unsynchronized execution. Removing only
the prepared guest wait while retaining its callback checks that guest
synchronization still depends on the original wait. Record those scheduling
controls as simulator evidence. Physical hardware may schedule unsynchronized
accesses differently.
