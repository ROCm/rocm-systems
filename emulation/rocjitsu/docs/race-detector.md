# Race Detector

The race detector checks register hazards and accesses to each workgroup's
LDS. On gfx1250 it can also compare ordinary vector global loads and stores
across waves in a dispatch, including workgroups that synchronize through a
cluster barrier. Enable [global memory checking](#global-memory-checking)
to check both ordering and cache visibility.

## Target scope

The race detector supports gfx942 (GFX9/CDNA3), gfx950 (GFX9/CDNA4) and
gfx1151 (GFX11.5/RDNA3.5), with end-to-end tests for each. Support for gfx1250
(CDNA5) is limited and under active development; end-to-end tests currently
cover its tensor DMA races (see Tensor DMA races below) and its counter-capacity
backpressure. The plugin also tracks partial waits and FLAT destination lanes on RDNA4.
Native tests cover CDNA1/2 counter capacity and EXEC-zero VMCNT accounting.

## Quick start

This section is a standalone guide to getting up and running with race
detection. For general rocjitsu build and usage instructions, see the
[README](../README.md). For an overview of the plugin system and sink
configuration, see [plugins.md](plugins.md).

Build rocjitsu (see [building.md](building.md) for details). You don't need a
physical GPU — the emulator runs entirely on the CPU.

```bash
cd emulation/rocjitsu
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

### Example: detecting a missing barrier

Here's a small HIP kernel with a missing `__syncthreads()`. Each thread writes
to shared memory (LDS) and then reads from where another thread wrote — without
a barrier. The reads race with the writes.

```c++
// race_example.hip
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

__global__ void transpose_lds(const int *in, int *out) {
  __shared__ int tile[128];
  int tid = threadIdx.x;
  tile[tid] = in[tid];
  // BUG: missing __syncthreads() — the read below may see
  // another thread's write before it has completed.
  out[tid] = tile[127 - tid];
}

void check_hip(hipError_t status) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "HIP error: %s\n", hipGetErrorString(status));
    std::exit(EXIT_FAILURE);
  }
}

int main() {
  int *d_in, *d_out;
  check_hip(hipMalloc(&d_in, 128 * sizeof(int)));
  check_hip(hipMalloc(&d_out, 128 * sizeof(int)));
  transpose_lds<<<1, 128>>>(d_in, d_out);
  check_hip(hipGetLastError());
  check_hip(hipDeviceSynchronize());
  check_hip(hipFree(d_in));
  check_hip(hipFree(d_out));
  std::puts("done");
}
```

Compile it with `hipcc` or `amdclang++`. The `--offload-arch` must match the
emulated GPU, which depends on the config file you pass to rocjitsu (e.g.
`gfx950_mi350x.json` emulates gfx950). If using `amdclang++`, pass `-O1` or
higher — the emulator does not currently support unoptimized (`-O0`) GPU code
objects. `hipcc` defaults to `-O3` so this isn't an issue there.

```bash
hipcc -o /tmp/race_example race_example.hip --offload-arch=gfx950
# or: amdclang++ -O2 -o /tmp/race_example race_example.hip --offload-arch=gfx950
```

Copy `configs/gfx950_mi350x.json` to `my_config.json` and enable the race
detector by adding these top-level settings to that configuration:

```json
{ "wait_checking": "on", "require_all_plugins": true, "plugins": { "race": {} } }
```

The race plugin requires ordinary register wait checking on every compute unit, with XCNT replay checking disabled. Set top-level `"wait_checking": "on"` or pass `--wait-checking=on`. The loader checks the effective per-CU settings, including overrides.

`require_all_plugins` makes a missing or invalid plugin fail initialization.
The example checks HIP errors and exits with a failure status in that case,
so a skipped detector cannot look like a successful race check.

Run it under the emulator:

```bash
$BUILD_DIR/tools/rocjitsu/rocjitsu --config my_config.json -- /tmp/race_example
```

A report identifies the conflicting instructions and their owning waves. This
report was captured from the gfx950 example above; PCs, register assignments,
and dispatch IDs can vary between builds and runs:

```
RACE kernel=transpose_lds symbol=_Z13transpose_ldsPKiPi dispatch=2 type=LDS access=read reg=508 wave=0 lane=0 wg=0,0,0 conflict=RAW producer_wave=1 producer_pc=0x71ba64c7d71c consumer_pc=0x71ba64c7d728 code_base=0x71ba64c7c000
Race on LDS byte 508 [workgroup (0, 0, 0), wave 0, lane 0]: read-after-write (RAW).
  Current access: read at PC 0x71ba64c7d728 (code object 0x1728).
  Conflict: transfer from VGPRs into LDS at PC 0x71ba64c7d71c (code object 0x171c), wave 1.
  Completion for wave 1 is not guaranteed; pending counters: lgkmcnt.
  The detector observed no synchronization between waves 1 and 0 for this access.
       Code object addresses; the code object is loaded at 0x71ba64c7c000.
       PC      Instruction
  ==>  0x171c  ds_write_b32 v0, v1  ; <-- wave 1
       Execution trace below is for wave 0.
       0x171c  ds_write_b32 v0, v1
       0x1724  v_sub_u32_e32 v1, 0, v0
  ==>  0x1728  ds_read_b32 v1, v1 offset:508  ; <-- wave 0 lane 0
END_RACE
```

This tells you that dispatch 2 of `transpose_lds` reported a race: wave 1 wrote
to LDS (`ds_write_b32`) and wave 0 read from the same address (`ds_read_b32`)
without a barrier in between. The `kernel` field is a compact display name, and
`symbol` is the exact ELF symbol when rocjitsu can resolve it. If a name cannot
be resolved, rocjitsu reports `?` for the unresolved field. The fix is to add
`__syncthreads()` between the write and the read.

The `conflict` field gives the hazard: `RAW`, `WAR` or `WAW`. `producer_pc` is
the earlier, conflicting access and `consumer_pc` the reported one; LDS reports
also give `producer_wave`. When rocjitsu knows where the kernel's code object is
loaded, `code_base` gives that address, and the description and trace show code
object addresses, which match `llvm-objdump` output for the code object.

The completion line refers to the conflicting memory operation. Here, wave 1
has not satisfied its `lgkmcnt` wait requirement. Even if that requirement
were satisfied by an `s_waitcnt`, wave 0's read would still need to be ordered
after wave 1's write. The synchronization line describes that separate
requirement. The unmarked `ds_write_b32` is wave 0's own execution of the
store; the marked write above it belongs to wave 1.

### Running your own application

Replace the binary path with your application. This works with any ROCm workload
— compiled HIP/HSA binaries, Python scripts using PyTorch or JAX, multi-process
launchers like `torchrun`, etc.

```bash
$BUILD_DIR/tools/rocjitsu/rocjitsu --config my_config.json -- ./my_app
$BUILD_DIR/tools/rocjitsu/rocjitsu --config my_config.json -- python my_script.py
```

To capture reports to a file instead of stderr (useful for CI or
scripted workflows), create the output directory with `mkdir -p /tmp/output`
and add a `sinks` section to your config:

```json
{
  "wait_checking": "on",
  "require_all_plugins": true,
  "plugins": { "race": {} },
  "sinks": { "types": ["file"], "dir": "/tmp/output" }
}
```

```bash
$BUILD_DIR/tools/rocjitsu/rocjitsu --config my_config.json -- ./my_app
# Reports are written to /tmp/output/race.log
```

## Reading a report

The human-readable heading names the affected register or LDS byte and identifies
read-after-write (RAW), write-after-read (WAR), or write-after-write (WAW). The
next lines identify the current access and the conflicting memory event by
where its data moves, such as from VGPRs into LDS. Register conflicts identify
the pending register result or source read, with its producer and consumer PCs.
Direct-to-LDS loads likewise say “load into LDS” because they can read global
memory or scratch. A FLAT instruction can load from different spaces in
different lanes, and scalar memory loads can read scratch. These events do
not retain that source. For LDS conflicts, atomic operations are described as
updates of LDS, with returned VGPR values mentioned when applicable.

For a pending LDS or register event, the report lists the completion counters that remain unsatisfied, using
the architectural wait names for the target. Internal GFX11 subsets are
displayed as their covering `vmcnt`, `vscnt`, or `lgkmcnt` domains. When the
event belongs to another wave, the report also states that the detector observed
no synchronization between the waves for this access. This can be a false
positive when the kernel uses a synchronization mechanism the detector does not
observe, such as an LDS barrier phase wait; see [Limitations](#limitations).
Completion and inter-wave synchronization are separate conditions; one wait
instruction is not a universal fix for every reported hazard.

Register reports include `producer_pc`, `consumer_pc`, and `counter` in the
`RACE` header. `reg` is the first register in the overlap, `width` is its
length in 32-bit register words, and `lanes` and `bytes` are overlap masks.
`required_wait` is the largest threshold that would clear this dependency
immediately before the consumer executes. Earlier waits may need a lower
threshold because additional operations can issue before the consumer.

An instruction's pending register reads produce one report, and its pending
writes produce another. The dependency with the lowest required wait names the
report, `registers` lists every pending register, and the description lists
the other dependencies with their producers and required waits. The completion
line gives the required threshold for each pending counter, such as
`vmcnt <= 1, lgkmcnt <= 0`. Waits for different counters are independent, so
each threshold is needed.

A register report describes the first racing execution of its instruction in
the dispatch. Later executions of the same instruction and access direction, by
any wave or along any path, are suppressed. After fixing a reported wait, rerun
the kernel to check other paths to the same instruction.

Each trace row is disassembled from its own captured bytes, so code rewrites or
unmapping do not change the reported instructions. Within the reporting wave,
the displayed span starts at the first matching producer PC and encoding and
ends at the last matching current access. Repeated producer executions with
identical PCs and encodings are not distinguished.

When the conflict belongs to another wave, the reporting wave's trace starts at
its own latest execution of the same instruction. Waves usually run the same
code, so this shows the path from that instruction to the reported access,
including any intervening waits or barriers. If the reporting wave never ran
that instruction, the report shows up to its last 16 instructions, limited by
`trace_context`.

The instruction table follows the reporting wave's execution order. An event
from another wave, or one older than the trace window, is shown separately.

Each wave retains 256 instruction records. The `trace_context` plugin option
controls how much of an excerpt is selected before eliding its middle. It
defaults to 128 records, split equally between the start and end. It accepts
integers from 2 to 256; an odd value gives the extra record to the end. Setting
it to 256 disables middle elision. For example:

```json
{ "wait_checking": "on", "require_all_plugins": true, "plugins": { "race": { "trace_context": 256 } } }
```

Keep `require_all_plugins` enabled when changing this option. An invalid value,
such as 257, otherwise warns and skips the detector instead of failing the run.

Synchronization and control-flow instructions remain visible in the middle,
even when they exceed the configured context. A gap of one instruction is
shown in full. The number of elided instructions is shown at each larger gap.
The fallback for a conflict never executed by the reporting wave remains the
last 16 instructions, or `trace_context` if smaller. Older unrecorded history
is identified separately; this option does not increase history storage.

Consecutive identical `s_nop` instructions in the selected context share a row
showing their execution count and final PC. Runs stop at a changed encoding,
nonsequential PC, elision gap, or marked instruction. This is display compaction:
context and gap counts still count individual executed instructions. Waits,
barriers (including split-barrier signals and LDS barrier arrivals), GWS
operations, and control-flow instructions are always shown individually.

The installed plugin writes a summary at destruction during VM teardown or
plugin-group replacement. The loader discards simulation output from rejected
candidates. The summary counts emitted reports and suppressed observations.
For register hazards, the detector suppresses repeats of a consumer PC and
access direction within a dispatch. A later consumer or the write half of a
read-modify-write can report the same pending producer. For LDS hazards, the
detector suppresses another report when either PC has already been reported in
that dispatch. Global reports use the ordered pair of PCs and conflict kind.
The structured `RACE` header and `END_RACE` delimiter let
tools consume individual reports as they are emitted, including in runs
that exit before the plugin writes its summary.

## Trace a workgroup

To follow LDS accesses, waits, and barriers across every wave of one workgroup,
add a `trace` object to the race plugin configuration:

```json
{
  "wait_checking": "on",
  "require_all_plugins": true,
  "plugins": {
    "race": { "trace": { "dispatch": 2, "workgroup": 0 } }
  }
}
```

Use the `dispatch` ID from the `RACE` header. The command processor assigns it
when it admits a packet, and each XCD has its own ID sequence. The ID follows
the dispatch through workgroup scheduling and completion. Across runs it can
vary if the command processor admits packets from independent queues in a
different order, the runtime submits different packets, or the XCD topology
changes. To reuse an ID from a report, keep the launch sequence and device
configuration the same.
`workgroup` is the zero-based linear workgroup ID. Both selectors are
unsigned 32-bit integers.

The race plugin writes `TRACE` lines to the same sink as its `RACE` reports.
Each instruction record has the workgroup-local wave index, PC, and EXEC.
LDS ranges are half-open intervals in the CU's LDS backing. A pair of
nonadjacent accesses can print `ranges=[0,4),[16,20)`. Routed ranges describe
the requested LDS bytes at issue. Barrier signal and pass records show when
those events occurred and identify the barrier round, including when a wave
passes its wait later. The `barrier` filter records barrier-state reads, DS
barrier-arrive instructions, and Global Wave Sync (GWS) operations at issue.
A `barrier_arrive` record shows an LDS barrier-cell update when it takes
effect, with its source, cell byte range, and whether it completed the phase.
This includes arrivals triggered by tensor DMA completion. Tensor DMA uses a
descriptor to compute its LDS ranges at issue, independently of EXEC. A
transfer can have empty ranges and still occupy a TENSORcnt slot.

The optional `events` array defaults to `["lds", "wait", "barrier"]`. Use
`["wait", "barrier"]` for just synchronization, or add `"instruction"` to see
every instruction, including those without an LDS byte record. Omitting
`trace` disables these records.

## What is a race?

A race occurs when the value read from a register, LDS or global memory is 'ambiguous'
due to unsynchronized access. By 'ambiguous' we mean that it is theoretically
possible to observe different values on different runs. On AMD GPUs, correct use
of `s_waitcnt` (to wait for a wave's own memory operations to complete) and
`s_barrier` (to synchronize waves within a workgroup) is required to avoid
races. Some examples:

1. A wave issues a global load into a VGPR, then reads that VGPR before issuing
   `s_waitcnt vmcnt(0)`. The load may not have completed, so the read value is
   undefined.
1. A wave issues a load into a VGPR, then an instruction overwrites that VGPR
   before the load completes. The load may complete later and clobber the
   instruction result.
1. One wave in a workgroup writes to an LDS address. Another wave reads from
   the same address without an intervening `s_barrier`. The read may see stale
   data because the write may not have completed from the reader's perspective.

## Global memory checking

Set `global_max_records` to a positive 32-bit unsigned integer to check
ordinary gfx1250 vector global loads and stores. The default is zero (off).
For example, add these settings to `configs/gfx1250_mi455x.json` in a copy
of the configuration.

```json
{
  "wait_checking": "on",
  "require_all_plugins": true,
  "plugins": { "race": { "global_max_records": 65536 } }
}
```

Suppose two workgroups each have one wave, and both access the same dword.
This handoff uses the user cluster barrier (CDNA5 ISA 5.6.6).

```text
Workgroup A                          Workgroup B
global_store_b32 ... scope:SCOPE_SE
s_wait_storecnt 0
s_barrier_signal -3                  s_barrier_signal -3
s_barrier_wait -3                    s_barrier_wait -3
                                     global_inv scope:SCOPE_SE
                                     global_load_b32 ...
                                     s_wait_loadcnt 0
```

- The store must complete before A's counted signal. Moving its drain below
  the signal loses the ordering even when the drain precedes B's signal.
  A partial wait orders only the operations it proves complete.
- B must acquire the release before loading. A workgroup barrier can relay
  ordering from the writer to the signaller or from a waiter to the reader.
  Each relay must pass its wait before it passes on the release.
- The WGP vector cache is write-through. A CU-scope load in another
  workgroup can hit stale data. The reader can issue `global_inv` or
  `global_wbinv` at SE scope or wider **after** acquiring the store.
  The invalidate orders subsequent loads without a separate wait.
  Alternatively, the load itself can use SE, DEV or SYS scope. A scoped
  load covers just that access. The final load wait protects result use.
  See the [GFX12.5 memory model and fence sequences](https://llvm.org/docs/AMDGPUUsage.html#memory-model-gfx12-5).

A `type=GLOBAL` report names a conflicting byte in `address` (hexadecimal
virtual address) and uses `reg=-1`. The header identifies the earlier
workgroup by its flat `producer_wg` ID and the reporting workgroup by its
`wg` coordinates. The marked instructions include both workgroup IDs, wave
indices and lanes. An unordered pair reports RAW, WAR or WAW depending on
the observed access order. WAW includes equal values and is independent of
`lds_waw`. An ordered store followed by a load without sufficient cache
visibility reports `VISIBILITY`, even if the emulator returned fresh data.
The detector selects one conflict per instruction, preferring missing
ordering over missing visibility.

The history is shared across a dispatch's workers and survives workgroup
exit. One record covers a run of adjacent active lanes accessing consecutive
bytes within a 64-byte bucket. A run crossing a boundary uses a record in
each bucket. A later ordered store replaces an earlier store only on the
bytes it overwrites. A later ordered read can likewise replace an earlier
read. Unordered readers and writers remain distinct. On exhaustion, the
plugin warns once per dispatch and continues to check retained ranges.
A quiet run with incomplete coverage can miss hazards.

The plugin copies addresses at routing. A blocked request can still be
cancelled. The detector publishes the access when the wave can advance,
before processing its next instruction, or at halt. Concurrent waves may
publish in either order, which can exchange RAW and WAR. Counter completion
stamps that issue with the epoch its wave can release. The detector uses
the clock of the actual barrier round consumed by the reader, including
when a later round completed while the earlier notification was pending.

## LDS write-after-write reporting

LDS write-after-write checking is off by default because the current check
does not compare stored values. It reports unordered overlapping writes even
when both write identical bytes, so their order does not change the value
left in LDS. We intend to add value-aware filtering for this case in a
follow-up.

When enabled, an instruction that writes bytes also written by an unordered
memory instruction is reported at the later write, even if no later
instruction reads those bytes. The check uses the existing LDS ordering,
wait and barrier rules, including the exemption for matching LDS atomics.
Enable LDS write-after-write checking with:

```json
{ "wait_checking": "on", "require_all_plugins": true, "plugins": { "race": { "lds_waw": true } } }
```

The `lds_waw` option also controls write-after-write reports in the
[LDS flush check](#lds-flush-reporting). LDS read-after-write and
write-after-read checks and register race checks remain enabled regardless of
this option. The detector continues tracking LDS writes for those checks.

## LDS flush reporting

gfx1250 requires an LDS flush between a DS or FLAT store to LDS and a later
tensor, asynchronous or cluster access to LDS. LLVM inserts the flush before
each such access under the subtarget feature
`needs-lds-flush-for-async-lds-access`
([llvm/llvm-project#250834](https://github.com/llvm/llvm-project/pull/250834)).
LLVM emits the flush as a `ds_or_b32` of zero from lanes 0 to 5 to one dword,
followed by `s_wait_dscnt 0`. The plugin recognizes the OR and tracks its
completion separately. It does not add up active lanes across instructions,
even when all the ORs target the same dword. An OR from other lanes, an OR of
a nonzero value or a FLAT atomic counts as a write, not a flush.

With `lds_flush` enabled, the plugin reports a tensor or asynchronous store
from LDS to global memory if it reads bytes written by a DS or FLAT instruction
without an intervening flush. To also check loads from global memory into LDS,
enable `lds_waw`: these loads overwrite the earlier write's bytes. Neither
option enables the other. In both modes, only DS and FLAT writes are tracked
as earlier writes. For example, the check does not cover a tensor load into
LDS followed by a tensor store from the same bytes.

Within a wave, the check considers writes issued before the copy. A write by
another wave must be ordered before the copy by a barrier or an LDS barrier
cell. Otherwise the two accesses race.

A flush by the writing wave is ordered after the wave's earlier
writes; a flush by another wave needs a barrier or barrier cell between the
write and the flush. A flush is ordered before a copy by the flushing wave once
a DS wait completes it, and before a copy by another wave once a barrier or
barrier cell orders it. A byte that a later write of the same wave overwrites is
checked only against the later write.

Suppose a barrier orders a DS store before a tensor store from the same bytes,
but a second DS store to those bytes races with the tensor store. The race is
present in either execution order. If the emulator issues the tensor store
first, it can also report a missing flush for the first DS store. If it issues
the second DS store first, that store has replaced the first in the tracker.
For a tensor load into LDS instead, both the write-after-write race and the
missing-flush check require `lds_waw`.

The check applies only to the issuing workgroup's LDS on CDNA 5, not to a
peer workgroup's LDS targeted by a cluster multicast. Both options are off
by default. To check both directions:

```json
{ "wait_checking": "on", "require_all_plugins": true, "plugins": { "race": { "lds_flush": true, "lds_waw": true } } }
```

Each finding is a `MISSING_FLUSH` block ending with `END_MISSING_FLUSH`. Its
header gives the copy's `pc` and `offset` from the kernel entry, the write's
`writer_wave`, `writer_pc` and `writer_offset`, and `bytes`, the lowest range of
bytes shared by the copy and the write. The plugin reports each pair of copy and
write instructions once per dispatch. Its summary counts the blocks.

The race checks treat a flush's `ds_or_b32` as an atomic update of LDS, whether
or not `lds_flush` is enabled. A copy that accesses the flush's dword and is not
ordered after the flush is reported as a `RACE` with the flush. The race checks
report an LDS race only if neither of its PCs has been reported in the dispatch.
After a copy's race with a flush, a later race of the copy with an unordered
store to other bytes is therefore not reported.

## What this plugin detects

- **Global races** (gfx1250, opt-in) across waves accessing overlapping
  bytes in one dispatch. See [global memory checking](#global-memory-checking).
- **VGPR races**: a vector register is read or overwritten by an instruction
  before a pending global or LDS load has completed (`s_waitcnt vmcnt` /
  `s_waitcnt lgkmcnt` insufficient). On GFX10, `DS_ORDERED_COUNT` supplies a
  whole-wave result under LGKMCNT and an outgoing contribution from the first
  active lane under EXPCNT. The detector warns when an instruction reads or
  overwrites the pending result. It also warns when an instruction overwrites
  the contributing lane of the outgoing VGPR before its EXPCNT event retires.
  Waiting for one counter leaves the other obligation in effect.
- **Scalar-register races**: an SGPR or TTMP is read or overwritten before a
  pending scalar-memory load has completed. A later scalar load to the same
  destination is also checked because scalar-memory results can complete out
  of order.
- **LDS races**: an LDS byte is read by one wave while another wave has an
  outstanding write to the same byte, or written by one wave while another
  wave has an outstanding read of the same byte, without an intervening
  barrier that orders them (see Barriers below);
  or a wave reads bytes targeted by its own outstanding direct-to-LDS operation
  before the required `s_waitcnt vmcnt`. A direct-to-LDS write over bytes of
  the same wave's pending DS read is also reported, on every target with
  direct-to-LDS, until a DS wait completes the read. That is a conservative
  rule: the ISA does not establish that the write waits for the read. Compilers
  can emit such a pair without a DS wait (on gfx1250, LLVM may place only
  `s_wait_kmcnt 0` between a `ds_load_b32` and a `global_load_async_to_lds_b32`
  to the same dword), and the detector reports it.
- **Tensor DMA races** (gfx1250): `tensor_load_to_lds` writes and
  `tensor_store_from_lds` reads are LDS events on `tensorcnt`. Any wave,
  including the issuing one, that reads a load's destination or overwrites a
  store's source before the transfer completes, through `s_wait_tensorcnt` or a
  full `tensorcnt`, is reported; other waves also need an `s_barrier`, or an
  arrival at an LDS barrier cell that they read (see LDS barrier cells). A load
  covers every element of its tile, including elements outside the tensor, which
  it zero-fills; padding bytes are excluded. A store covers only the elements
  inside the tensor. Either way, only bytes inside the wave's LDS allocation are
  tracked, because bytes past it are not transferred: an i32 at offset 254 of a
  256-byte allocation contributes only bytes 254 and 255. Transfers from one
  wave complete on `tensorcnt` in issue order (CDNA5 ISA 10.11.1), so a partial
  `s_wait_tensorcnt` or a full `tensorcnt` retires the oldest. The ISA does not
  specify the relative timing of their LDS reads and writes, so as a
  conservative rule the detector reports a tensor load and a tensor store from
  the same wave that touch the same LDS byte, in either order, until
  `s_wait_tensorcnt` or a full `tensorcnt` retires the earlier one. Two stores
  of the same tile only read it, which is safe; two loads over the same bytes
  are an LDS write/write conflict, reported under the same rule when `lds_waw`
  is enabled. Each instruction is registered when it issues, as other memory
  instructions are, so an instruction that moves no data still occupies its
  `tensorcnt` slot, and a transfer that waits for memory is pending from the
  moment it issues.
- **Async copy races** (gfx1250): `global_load_async_to_lds_*` and
  `cluster_load_async_to_lds_*` writes and `global_store_async_from_lds_*` reads
  are LDS events on `asynccnt`, one per instruction, with each lane's bytes at
  its LDS address. Any wave, including the issuing one, that reads a load's
  destination or overwrites a store's source before `s_wait_asynccnt` is
  reported; other waves also need an `s_barrier`, or an arrival at an LDS
  barrier cell that they read (see LDS barrier cells). Async copies may access
  LDS out of order with each other (CDNA5 ISA 10.8), so a store is also reported when it reads bytes
  of the same wave's pending async load, and an async load when it overwrites
  the source of the same wave's pending async store. The ISA does not
  establish the LDS access order of an async copy relative to DS instructions
  or tensor DMA, so as a conservative rule the detector also
  reports a store that reads bytes of the same wave's pending DS write or tensor
  load, until a DS or tensor wait completes it. Compilers can emit such a pair
  without a DS wait (on gfx1250, Clang places no `s_wait_dscnt` between the
  `ds_store_b32` of a shared-memory assignment and a following
  `global_store_async_from_lds_b32` builtin that reads the same bytes), and the
  detector reports it. Async loads complete in issue order with other async
  loads and async stores with other async stores, but loads and stores
  complete out of order with each other, so a partial `s_wait_asynccnt`
  retires the oldest of each kind only when the count guarantees it: after a
  load and then a store, `s_wait_asynccnt 1` retires neither. `ds_atomic_async_barrier_arrive_b64` also completes on `asynccnt`, in
  order with async loads (10.8), so partial waits count it with the loads. The
  ISA specifies out-of-range LDS behavior for async loads only: their LDS write
  is dropped (CDNA5 ISA 3.3.3). As modeling choices, a load lane with any byte
  past the wave's LDS allocation writes nothing and is not tracked, while a
  store lane reads, and is tracked for, the bytes of its source inside the
  allocation, and zeros past it, so every byte a store may read is tracked. A
  copy with no active lanes touches no LDS but issues and counts on
  `asynccnt`; the hardware may skip it only when no load, store, async or
  tensor operation is pending (3.2.2.1), and counting it then retires no later
  copy early. Either way, the instruction occupies its `asynccnt` slot.

Detection is at byte granularity: D16 (half-register) loads only flag races on
the affected bytes, and LDS races are tracked per byte.

## How it works

### Workgroup lifetime

Participating waves share ownership of their workgroup's race detector. Each
wave's plugin state holds an aliasing pointer to its detector-owned history.
Halting or cancelling a wave releases that pointer and its instruction trace,
but surviving peers keep all histories, including those of ended waves.
Ending a wave does not establish LDS ordering with its peers.

The last wave normally releases the detector. A clustered workgroup can
halt while its signal is queued for completion. The plugin then keeps its
detector until the command processor drains those completions and retires
the workgroup. A placement rollback releases the cancelled waves. Dispatch
completion or queue cancellation releases the dispatch's kernel name, report
sites and global history. Aggregate counts live for the lifetime of the plugin.

### Event lifetime

The plugin records LDS accesses as **events** that go through the
following lifecycle:

1. **ACTIVE** — the operation is in flight. Ordinary DS operations issued by
   the same wave remain ordered with respect to each other, so a later
   same-wave DS read or write does not race solely because the earlier DS event
   is still active. The detector applies this same-wave LDS-byte ordering to a
   FLAT lane routed through the LDS aperture. On RDNA1/2 and CDNA1–4 this is
   a simulator model without independent hardware qualification. The GFX10
   FLAT-store/DS-read regression exercises the model. Returned VGPRs have
   separate, target-specific writeback and wait rules.
   Direct-to-LDS VMEM writes still require the owning wave to
   wait for `vmcnt` before reading the destination bytes. Tensor DMA transfers
   complete in issue order, but as a conservative rule an active tensor load or
   store still conflicts with a later, overlapping transfer in the other
   direction from the same wave (see Tensor DMA races above). An active async
   store's LDS source likewise conflicts with any later, overlapping LDS write
   from the same wave (see Async copy races above). With `lds_waw` enabled,
   the detector also reports two tensor loads or two async loads from the same
   wave that write overlapping LDS bytes while the first load is pending.
1. **WAVE_COMPLETE** — all counter obligations have been satisfied. The owning
   wave can reuse the result. The detector keeps the LDS bytes or attached
   source reads so that it can check unsynchronized accesses from peer waves.
1. **RETIRED** — neither counter tracking nor peer-wave checks need the event.
   Wave-local events and transfers without LDS evidence retire on their last
   counter completion. Completed LDS evidence retires once every other live
   wave has acquired it through a barrier or an LDS barrier cell. A workgroup
   with one remaining wave can retire it immediately.

The registry periodically compacts a completed prefix. It drops retired records
and moves surviving peer evidence to a sparse table under its original event
ID. An older active event can delay compaction.

### Barriers

On gfx1250, `s_barrier_signal` neither blocks nor waits for a memory counter.
The separate `s_barrier_wait` blocks until a round completes. A workgroup
round needs every wave to signal or end. A named round completes when a
signal or departure brings the signal count to at least the current member
count (CDNA5 ISA 5.6 and 15.3). The detector recognizes a direct handoff
when both conditions hold.

- The issuing wave completed the event through a wait or counter-capacity
  backpressure before its own signal or departure.
- The accessing wave issued the access after its own wait.

The detector models each round of a barrier as a release/acquire channel. A
signal releases what the wave has completed, and what it has acquired from
earlier rounds; passing the wait acquires everything released into the round
that set the wave's completion bit. Ordering is transitive, so waves can pass
ordering through named barriers, and an LDS event is retired once every other
live wave has acquired it. A wave that ends releases its completed events into
every later workgroup round it had not signalled, because such a round cannot
complete until the wave ends; named and cluster rounds, which can complete
without it, do not. A round the wave had signalled before ending can also
complete without its end, so it orders only what that signal released. A named
round orders events only for the waves that joined it.

A cluster round counts one signal from each participating workgroup. Each
signal captures what its wave completed or acquired by that point, including
through an earlier workgroup barrier. The detector combines those snapshots
at round completion. Each wave acquires them when it passes the wait for that
round. If its completion bit was already set, the wave still waits for the
earlier round. A later signal carries an earlier round's ordering only if
the signaller acquired it. A workgroup that halts before the command
processor delivers a completed round still contributes its counted signal.
Retiring the workgroup withdraws its signals from incomplete rounds. The
cluster and cluster trap bits are independent.

The ordinary epochs in a clock cover the waves in the cluster, indexed by
workgroup rank and wave within the workgroup. A peer can pass ordering back
to another wave of the original workgroup. LDS ranges, in-flight handoffs at
barrier cells, and retirement of LDS history stay local to the workgroup.

A named barrier has two counts. A signal increases the number of arrivals
in the current round. A joined wave executing `s_barrier_leave` lowers the
number of arrivals required. Suppose A, B and C have joined barrier 1 with a
threshold of two. Each column is in program order.

```text
A                     B                     C
s_barrier_signal 1    ds_store_b32 v0, v1   s_barrier_wait 1
                      s_wait_dscnt 0        ds_load_b32 v2, v0
                      s_barrier_leave
```

A supplies the only signal. C needs B to lower the threshold to one, so C
acquires B's completed store whether B leaves before or after A signals.
Moving the drain after the departure leaves the store unordered.

The detector keeps the releases of departing waves with the threshold.
Each completed round takes a copy for the waves whose waits it arms. These
releases survive later rounds and an `s_barrier_init` that preserves the
threshold. An INIT or SIGNAL that assigns a threshold discards them, even
if the value is unchanged. An unread notification retains its own copy.
In the emulator, a further LEAVE at threshold zero can complete a round on
its own. Only that departure contributes to the new notification.

If D can also signal, A and D can release C before B writes. The detector
reports that conflict when A and D complete C's round. It can stay quiet
when B leaves in time to release C. This is the same scheduling limitation
as for competing signals, described below. The detector also does not infer
ordering from an ordinary LDS publication flag.

A wave can also observe signals without waiting. Bits 22:16 of the state
returned by `s_get_barrier_state` give the number of signals the round in
progress has counted (CDNA5 ISA 5.6, Table 22). A wave that reads the count
acquires what those signals released, as passing the wait acquires a completed
round. This recognizes a consumer that polls for a producer's arrival before
supplying its own.

```asm
; wave 0, producer
    ds_store_b32 v0, v1
    s_wait_dscnt 0
    s_barrier_signal 1
    s_barrier_wait 1

; wave 1, consumer
poll:
    s_get_barrier_state s0, 1
    s_wait_kmcnt 0
    s_and_b32 s0, s0, 0x7f0000
    s_cmp_lg_u32 s0, 0x10000
    s_cbranch_scc1 poll

    ds_load_b32 v2, v0  ; ordered
    s_barrier_signal 1
    s_barrier_wait 1
```

Named barrier 1 has member count two, so the round cannot complete, and the
count cannot reset, until wave 1 signals after its load. A count of one
therefore identifies wave 0's signal, which followed its completed store. If
wave 0 signalled before `s_wait_dscnt 0`, the same count would not order the
store, and the load is reported.

Only the reading wave acquires, and only the signals counted when it reads.
Reading the signal count never acquires a threshold reduction by LEAVE.
A count read before the producer's signal acquires nothing, and a signal
from another producer counted after the read is not acquired. A read of a
count that a completion has reset acquires nothing either. The simulator
does not report which workgroups contributed to a cluster count read, so
the detector acquires cluster releases only on a passed wait.

The ordering recorded by a counted barrier depends on which signals reached
its threshold in this execution. For example, A and B each complete a write
to a different LDS tile and signal a named barrier with member count one. C
has joined that barrier and waits once, then reads only A's tile. If A's
signal completed the round C acquires, the read is ordered; if B's signal
completed it, the detector reports a race with A. Reading both tiles exposes
an unacquired producer in either order. Member count two orders both writes
when each producer signals once and completes its write before signalling.

The detector follows the executed rounds. It does not explore other legal
orders of signals and departures. When scheduling determines which waves
contribute, a clean run does not establish that the other schedules are
race-free. This limitation can arise with ordinary signal/wait instructions,
without polling or another unmodeled synchronization mechanism.

A completed LDS event stays in the history, and is still checked, until every
other live wave of the workgroup has acquired it. A workgroup in which some
wave never passes a barrier wait or reads an LDS barrier cell the event was
released into, or whose waves synchronize only through named barriers among
subsets, therefore keeps its completed events until those waves end. Each wave's completed events are kept in the order of the signals
that release them, and a cross-wave check scans only the ones the accessing
wave has not acquired: waves that keep exchanging LDS data through a named
barrier do not rescan each other's ordered accesses, which remain in the
history for the waves outside the barrier.

The simulator also reports RDNA4's separate signal and wait through this
model. Targets with a single `s_barrier` instruction are handled with
every member's signal and wait at the point where the barrier resolves.

The detector reports an access in the window between a wave's signal and its
wait, and an event completed after its wave's signal, on every interleaving of
the waves:

```asm
; wave 0                         ; wave 1
ds_store_b32 v0, v1
s_barrier_signal -1              s_barrier_signal -1
s_wait_dscnt 0                   s_barrier_wait -1
s_barrier_wait -1                ds_load_b32 v2, v0   ; race: the store
                                                      ; completed after the signal
```

### LDS barrier cells

On gfx1250 waves can also synchronize without blocking, through an LDS barrier
cell: a 64-bit LDS word holding a pending count and a phase (CDNA5 ISA 11.2.2).
A wave arrives at the cell, which decrements the count; when the count rolls
under, the phase changes. Other waves poll the cell with an ordinary load and
proceed once they see the new phase.

The detector treats a cell as another release/acquire channel on the same
clock as barriers:

- **An arrival releases.** It releases what the wave has completed and what it
  has acquired, as a barrier signal does.
- **An arrival hands off pending operations.** The wave's pending operations
  that the arrive is ordered after have executed in LDS by the time the arrival
  does, although the wave has not waited for them, so the arrival hands them
  off to the waves that read the cell:

  | Arrival | Pending operations it hands off |
  | --- | --- |
  | `ds_atomic_barrier_arrive_rtn_b64` | The wave's earlier DS operations and the LDS lanes of its FLAT operations: the arrive "is ordered with other LDS operations" (11.2.2), and FLAT and LDS instructions "stay in order as they move through LDS" (5.7.1.3). |
  | `ds_atomic_async_barrier_arrive_b64` | The wave's earlier async loads to LDS: the arrive executes "only when all previously issued asynchronous loads have completed" (15.15). |
  | A tensor transfer's completion arrival (10.11.3) | That transfer and the wave's earlier tensor transfers, which complete in issue order (10.11.1). |

  A producer can therefore hand off an async load or a tensor load without ever
  waiting on `asynccnt` or `tensorcnt`. A handoff is carried only by what is
  ordered after the operation: the wave's later arrivals of the same kind, and
  whatever a wave that acquired the handoff releases afterwards. The wave's own
  barrier signal, and its arrival of another kind, do not carry it, so a wave
  that only passes an `s_barrier` with the producer is still reported until
  the producer waits for the operation. Handing an operation off orders it for
  other waves only; the detector still reports its own wave's access until the
  wave waits for it (see Limitations).

  Operations of any other class are not handed off: a pending async store's
  LDS source (async stores complete out of order with async loads, 10.8), a
  pending tensor transfer at a DS or async arrive, a pending DS operation at an
  async arrive. For a tensor transfer at an async arrive the ISA is not
  consistent. 11.2.2 says the async arrive "follows previous async operations
  including TDM", and 10.11.3 says a transfer moves its data with
  `GLOBAL_LOAD_ASYNC` operations and sends its own arrival "to keep ordering
  of operations between descriptors of the same wave". But 10.11.1 says tensor
  instructions "are unordered with respect to other types of memory
  instructions", and 15.15 has the arrive wait only for "all previously issued
  asynchronous loads". The detector takes the reading that hides no race, so a
  tensor load needs `s_wait_tensorcnt` before a
  `ds_atomic_async_barrier_arrive_b64` hands it off, and a transfer's own
  arrival does not hand off the wave's earlier async loads.
- **A read of the cell acquires.** A wave that loads any byte of the cell's low
  dword, which holds the phase, acquires every phase of that cell that has
  completed, when the load issues. So does `ds_atomic_barrier_arrive_rtn_b64`,
  which returns the cell; `ds_atomic_async_barrier_arrive_b64` returns nothing
  and acquires nothing. A wave that reads the cell before a phase completes
  acquires nothing from that phase, even from waves that have already arrived.
- **The cell itself.** An arrival updates the cell atomically, so it does not
  race with a read of the cell or with another arrival. It does race with a
  plain store to the cell that nothing orders, so the store that initializes a
  cell has to be ordered before the first arrival. For a store by another wave,
  that takes a wait and a barrier, or an arrival at another cell that the
  arriving wave has read. For the same wave, a DS store needs no wait before the
  wave's `ds_atomic_barrier_arrive_rtn_b64`, which stays in order with it, and
  a `s_wait_dscnt` before its `ds_atomic_async_barrier_arrive_b64` or before a
  tensor transfer that arrives at the cell. An async load to the cell stays in
  order with the same wave's `ds_atomic_async_barrier_arrive_b64` (11.2.2).
  A tensor transfer's arrival lasts as long as the transfer: a plain store to
  the cell after the transfer issues races with the arrival until the transfer
  is ordered before the store, by the transfer's wave waiting on TENSORcnt and,
  for another wave, a barrier, or by the storing wave reading the cell once the
  phase completes. The arrival shares the transfer's one TENSORcnt slot.

```asm
; wave 0                                 ; wave 1
global_load_async_to_lds_b32 v1, v0, s[0:1]
ds_atomic_async_barrier_arrive_b64 v2    poll: ds_load_b32 v3, v2
                                               s_wait_dscnt 0
                                               ; loop until the phase bit flips
                                         ds_load_b32 v4, v1   ; ordered
```

The simulator reports each arrival to plugins, once per active lane for the DS
instructions and once per tensor instruction. A `ds_atomic_barrier_arrive_rtn_b64`
with an update value of zero reads the cell without arriving, so it acquires
but releases and hands off nothing. An operation handed off while pending
stays in flight, and then in its wave's history, checked and skipped as
ordered for the waves that acquired the handoff, until its wave completes it
and every other live wave has acquired that completion.

Issued generic FLAT occupies both the vector-memory and LDS counters.
The core scoreboard tracks each returned lane on the counter for its
resolved route. In a mixed access, the VMEM wait releases the VMEM and
scratch results and the LDS wait releases the LDS results. For a routed
store, the LDS counter tracks its LDS byte accesses. LDS byte conflicts
between waves also require workgroup synchronization. Empty-EXEC generic
FLAT on CDNA1–4 remains unqualified.

Routing preserves the decoded completion ordering for each issued counter.
Generated VMEM/FLAT stores and atomics do not carry an EXP completion
obligation. CDNA4 FLAT completion stays unordered in the model.

Functional counter acquisition, the core scoreboard and the LDS detector account for the two
positions even when all requests use one domain. Both capacity constraints
apply before the address is read.

Global and scratch lanes share the VMEM domain.
Functional execution completes retryable global/scratch work before accessing LDS.
LDS validation and interval registration are bounded by the CU backing capacity.
For RDNA4 FLAT LDS, they also stop at the captured workgroup allocation end,
retaining only complete memory elements; a lane whose first element does not fit
records no LDS bytes, and an atomic requires its whole element. This end is the
modeled `lds_base + lds_size`, including current 256-byte scheduler rounding;
PM4 sizes may already be 512-byte multiples, and target allocation and encoding
granules remain unmodeled. Out-of-bounds addresses preserve register and counter
dependencies without recording LDS bytes. DDS has no emulator backing and faults
before execution.

An all-ones wait-count field is the architectural “do not wait” value. CDNA's
four-bit `lgkmcnt(15)` and six-bit `vmcnt(63)` therefore retire no events;
`lgkmcnt(14)` and `vmcnt(62)` are the largest values that can impose an
explicit wait. Hardware also prevents counter overflow by stalling issue.

The physical LGKMCNT capacity is shared by every event accounted to LGKMCNT,
including LDS, GDS, scalar-memory, and message operations. Sharing that counter
does not mean those event classes complete in order with each other. The
detector therefore retires only the oldest prefix that is provably complete in
an ordered class. For example, a new LGKM-counted instruction issued after 15
pending local-LDS operations proves that the oldest LDS operation completed,
even when the new instruction is scalar memory or GDS. Mixed-class pressure
that does not identify a completed event remains conservatively pending. VMCNT
is handled the same way for its 63-entry ordered non-FLAT VMEM class.

The detector's persistent counter accounting is limited to operations routed
through rocjitsu's memory pipelines. A narrow `s_sendmsg*` fallback applies
issue-time pressure: one LGKMCNT token on the pre-GFX12 capacity targets (CDNA1
through CDNA4 and GFX11), and on gfx1250 one KMcnt token, or two for
`s_sendmsg_rtn_*`, which also counts its returned data (CDNA5 ISA 5.4). On
gfx1250 that pressure cannot complete anything, because the only events the
detector registers on KMcnt are scalar loads, which complete out of order.
Message occupancy and returning message results are not retained as pending
events. Timestamp-query operations such as `s_memtime` and `s_memrealtime` are
not accounted for, nor are the gfx1250 barrier instructions that use KMcnt:
`s_barrier_signal_isfirst`, `s_get_barrier_state` and `s_barrier_leave` (CDNA5
ISA 5.6.3). These operations therefore remain unsupported rather than being
treated as complete message, timestamp or barrier modeling. Leaving out a
counter's operations only makes its capacity model conservative: the detector
can miss a completion, never retire too much.

For example, CDNA cannot issue the final scalar load below while all 15 earlier
LGKM tokens remain outstanding:

```asm
ds_read_b32 v0, v16
ds_read_b32 v1, v16
; ... 13 more ordered LDS reads, through v14 ...
s_load_dword s4, s[2:3], 0
```

The scalar load can issue only after the LGKMCNT value drops below its
four-bit capacity. Because all preceding operations are ordered LDS reads, this
proves that the oldest read into `v0` completed. If those pending operations
belonged to different or unordered classes, the capacity stall would not prove
which individual event completed.

On RDNA1 and RDNA2, GDS loads and returning atomics expose their destination through
LGKMCNT. EXPCNT separately protects the source VGPRs and EXEC from overwrite.
A wait on only one counter releases only its associated dependency.

The detector records the target-specific wait-counter family on every event.
It handles both the combined wait fields and the standalone counter forms on
supported targets, for example:

```asm
s_waitcnt vmcnt(0) lgkmcnt(0)  ; combined fields
s_waitcnt_vmcnt null, 0        ; standalone VMCNT form
s_waitcnt_lgkmcnt null, 0      ; standalone LGKMCNT form
```

On CDNA1 through CDNA4, VMCNT holds up to 63 positions and LGKMCNT up to 15.
On RDNA1 through RDNA3.5, both hold up to 63. Vector stores use a separate VSCNT
on these RDNA targets. On RDNA4 and CDNA5 the detector applies the limits of
the individual counters used by the operation. LOADCNT, STORECNT, DSCNT,
SAMPLECNT, ASYNCCNT and TENSORCNT hold up to 63 positions where implemented,
KMCNT holds up to 31, and BVHCNT and EXPCNT hold up to 7. Generic FLAT
uses the target-specific admission rules above.

On CDNA1 through CDNA4, the detector retains ordered VMCNT slots for buffer,
global and scratch instructions issued with EXEC zero. These slots count
toward backpressure and partial waits but have no register or LDS accesses.
For example, after an active buffer load and an EXEC-zero buffer load,
`s_waitcnt vmcnt(1)` completes the older load.

EXEC-zero DS and generic FLAT instructions remain outside this accounting.

On gfx1250 it is modeled for each split counter: LOADcnt, STOREcnt, DScnt,
ASYNCcnt and TENSORcnt are 6-bit counters and KMcnt is a 5-bit counter (the
counter table in CDNA5 ISA 5.7.1), so each holds 63 tokens, or 31 for KMcnt.
These are the capacities the core memory-wait checker uses. Each counter
constrains only its own events: STOREcnt pressure does not complete a pending
load, and a scalar load does not complete a pending DS operation. Async loads
and async stores share ASYNCcnt but complete in order only within their own type
(CDNA5 ISA 10.8), so a full ASYNCcnt completes the oldest async load only when
async loads alone fill it, and likewise for stores. Scalar loads complete out of
order (CDNA5 ISA 5.7.1.1), so a full KMcnt never completes one. A memory
instruction issued with wave EXEC zero counts unless the counters its encoding
names are all zero (CDNA5 ISA 3.2.2.1): LOADcnt, STOREcnt, ASYNCcnt and
TENSORcnt for VMEM, DScnt for LDS, and all of them for FLAT. On those counters
it applies backpressure and keeps its slot, recorded as an event with no
registers or LDS bytes, so later capacity checks and partial waits count it.
That is safe even if the instruction was skipped: those counters were then zero,
so the earlier operations on them had completed. Its other counters are left
out: `ds_atomic_async_barrier_arrive_b64` is an LDS instruction that counts on
ASYNCcnt, so with EXEC zero it may be skipped while async loads are pending, and
it proves none of them complete.

An ordinary buffer load with a non-buffer resource TYPE returns no data
(CDNA5 ISA 9.6), but applies LOADcnt backpressure and retains its ordered slot.
For example, an ordinary load followed by a TYPE-mismatched buffer load and
`s_wait_loadcnt 1` makes the first load ready. The second load leaves its
VGPR destination unchanged and creates no register dependency. Other
TYPE-mismatched VBUFFER operations retain the plugin's conservative omission
policy pending validation of their counter behavior; that policy can produce
false positives. No hardware validation of the TYPE-mismatch accounting is
claimed here.

`global_inv` counts on LOADcnt, and `global_wb` and `global_wbinv` on STOREcnt (CDNA5 ISA 5.7.1.2), and
none of them is skipped for EXEC zero (CDNA5 ISA 3.2.2.1), so each applies
backpressure on its counter when it issues. Each then keeps its slot, recorded
as an event with no registers, in order with the VMEM operations on its
counter, so later capacity checks and partial waits count it. The LDS lane
permutes (`ds_permute_b32`, `ds_bpermute_b32`, `ds_bpermute_fi_b32`) and
`ds_swizzle_b32` use the LDS hardware without LDS memory (CDNA5 ISA 11.2.3),
and LDS operations count on DScnt and are kept in order (CDNA5 ISA 5.7.1.4), so
each applies DScnt backpressure when it issues and keeps its slot in order with
LDS operations. `ds_nop` does the same, following the core memory-wait
checker's model, since the ISA describes it only as "Do nothing". Tensor
DMA instructions apply TENSORcnt backpressure when they issue, before their LDS
bytes are checked, so the oldest transfer a full TENSORcnt completes does not
conflict with the new one. Every generic FLAT applies backpressure to both DScnt
and LOADcnt or STOREcnt when it issues, whichever memory its addresses resolve
to, because it increments both (CDNA5 ISA 5.7.1.3). The slot it takes in a
domain its addresses did not use is recorded as an event with no registers or
LDS bytes, in order with that domain's other operations, so later capacity
checks and partial waits count it as hardware does. The FLAT's own result still
depends only on the domains its addresses used.

A zero wait completes every event on the selected counter. On RDNA1/2,
ordinary VMEM loads and image samples advance VMCNT in issue order, so a
partial wait counts younger loads of either kind. Their register writes can
complete out of order across the two kinds. The detector checks overlapping
destinations separately when deciding whether to report an overwrite.

Inline `IMAGE_GET_LOD` on GFX10/11 and `IMAGE_GET_RESINFO` occupy VMCNT
(LOADCNT for GFX12 RESINFO). The detector tracks the VGPRs and lanes written
by each successful query. GET_LOD uses sample writeback order and GET_RESINFO
uses ordinary load writeback order.

The plugin checks each LDS access against outstanding accesses to the same bytes.
It reports read-after-write and write-after-read hazards, and write-after-write
hazards when `lds_waw` is enabled. For VGPRs and scalar registers, the core checker
flags a write that a pending asynchronous load could clobber. It also detects
WAW between scalar loads targeting the same SGPR or TTMP.

On architectures where scalar-memory and data-share operations use a combined
`lgkmcnt`, a nonzero partial wait cannot identify which scalar destination has
completed. Those scalar destinations remain pending until `lgkmcnt(0)`. The
same partial wait can still retire older data-share operations that are provably
complete from their in-order completion rule.

**LDS race detection** uses coarse-grained counters (one per 16-byte chunk) for
fast-path checks, with interval-based overlap scanning as a fallback. Live
events are split by direction so that RAW and WAR hazards are checked
independently. An RDNA2 LDS atomic places the same event in both histories.
Naturally aligned atomics of the same width can operate on the same word.
A returning atomic also protects its result VGPR until its counter completes. Chunks containing only ordinary LDS accesses from the accessing
wave can bypass the interval scan because those operations are ordered. A
mixed chunk uses the scan until its count drains. The history remains available
for checks by other waves until a barrier orders it for all of them. Direct-to-LDS and unordered
memory operations still require their own completion checks.
For a DS or FLAT instruction, the plugin first merges the active lanes' byte
ranges into intervals and checks the chunk counts under them. When a chunk can
hold a conflict, it scans the events once for the instruction, against all of
its intervals. The per-lane checks, which report each conflicting lane, run
only when that scan finds an event that conflicts. The same intervals become
the instruction's event.

For indexed RDNA1/2 LDS instructions, the byte checks use the same workgroup
allocation bounds as execution. The two addresses of a dual operation are
checked independently. On RDNA1/2, an `LDS_DIRECT` source checks the actual
byte, halfword or DWORD read by the instruction against pending writes. A
completed read also protects those bytes against a conflicting write from
another wave until workgroup synchronization.

**Register race detection** uses the core memory-wait scoreboard. Each finding identifies the overlapping registers, lanes and bytes, the instructions involved, the wait counter and its sufficient threshold at the consumer. Tracking is at byte granularity within
each 32-bit VGPR so that D16 instructions do not cause false positives when the
other half is accessed independently.

### Worked example

The transpose kernel above compiles to something like this (simplified):

```asm
ds_write_b32 ...                ; tile[tid] = in[tid]
s_waitcnt lgkmcnt(0)            ; wait for own LDS write
                                ; BUG: no s_barrier here
ds_read_b32 ...                 ; out[tid] = tile[127 - tid]
```

Two waves in the same workgroup execute this code. Each wave's write address
overlaps the other wave's read address (because `127 - tid` crosses the wave
boundary). Below is one possible interleaving — the detector will find the race
regardless of the order the waves execute in:

1. **Wave 0 executes `ds_write_b32`.** The detector allocates an event for the
   LDS write. Status: **ACTIVE**. The event records the byte range written
   (lane 0 writes bytes 0–3 for `tile[0]`) and is added to the live write list.
   Coarse-grained write counts (one counter per 16-byte chunk) for the affected
   region are incremented.

1. **Wave 0 executes `s_waitcnt lgkmcnt(0)`.** This drains wave 0's lgkmcnt
   counter. The write event transitions from **ACTIVE** to **WAVE_COMPLETE**. It
   is now safe for wave 0 to access those bytes, but the event remains in the
   live write list — other waves have not synchronized yet.

1. **Wave 1 executes `ds_write_b32`.** A separate event is allocated for wave
   1's write (lane 63 writes bytes 508–511 for `tile[127]`). Status: **ACTIVE**.

1. **Wave 1 executes `s_waitcnt lgkmcnt(0)`.** Wave 1's event transitions to
   **WAVE_COMPLETE**.

1. **Wave 0 executes `ds_read_b32`.** Lane 0 reads `tile[127 - 0]` = bytes
   508–511, the address wave 1 wrote. The detector validates that no live writes
   overlap:

    - *Fast path*: the write count for the 16-byte chunk containing byte 508 is
      non-zero (wave 1's write is still live). Falls through to slow path.
    - *Slow path*: scans live write events. Finds wave 1's event covering bytes
      508–511. The event is **WAVE_COMPLETE**, not **RETIRED**, and the accessing
      wave (0) differs from the owning wave (1).
    - **Race reported.**

1. **What `s_barrier` would fix.** If an `s_barrier` had appeared between steps
   4 and 5, the detector would flush all **WAVE_COMPLETE** events to
   **RETIRED**: they are removed from the live write list and the chunk-level
   write counts are decremented back to zero. The subsequent read validation
   finds no live writes — no race.

## Directory layout

Source files are under `lib/rocjitsu/src/rocjitsu/vm/plugins/race_detector/`:

```
race_detector/
├── plugin.h/.cpp            rocjitsu plugin adapter (translates hooks to core API)
└── core/                    event tracking and lifetime
    ├── race_detector.h/.cpp  main detector: event allocation, validation, retirement
    ├── wave_race_state.h/.cpp  per-wave LDS events and wait-counter resolution
    ├── global_history.h/.cpp  dispatch-wide global ranges and visibility
    ├── event_registry.h      append-only event store with prefix trimming
    ├── interval_set.h        half-open byte range tracking for LDS
    ├── lds_flush.h           LDS writes awaiting a flush before a copy (gfx1250)
    ├── types.h               core enum types and structs
    ├── common_register.h     memory event types and ordering
    └── dim3d.h               3D coordinate helpers
```

Explicit wait decoding is shared with the core checker in
`lib/rocjitsu/src/rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h`.

## Tests

Tests are part of the rocjitsu test suite (`emulation/rocjitsu/tests/`):

- `race_detector_tests.cpp` — drives `RaceDetector` and `WaveRaceState` directly
  via `race_test_builder.h`, covering LDS bytes, direct-to-LDS transfers, EXEC masks,
  multi-workgroup, and mixed counter scenarios.
- `race_detector_register_test.cpp` — checks core register findings and their reports with executed instructions.
- `cdna5_cluster_test.cpp` and `cdna5_global_race_test.cpp` exercise repeated
  cluster rounds, private LDS, shared global bytes and warm-cache handoffs.
- `race_detector_counter_capacity_tests.cpp` — counter-capacity backpressure,
  for the combined counters before GFX12 and the gfx1250 split counters.
- `interval_set_tests.cpp` — unit tests for `IntervalSet`.
- `lds_flush_tests.cpp` — unit tests for `LdsFlushTracker`: which writes and
  flushes it retains, and the number of calls to its `OrderedBefore` function.
- `execution_plugin_race_test.cpp` — drives the plugin's hooks, including
  tensor DMA transfers, async copies, LDS barrier cells and the LDS flush check
  on gfx1250.
- `wait_hazard_test.cpp` — wait/readiness tests shared with the core checker.
- The `race` suite in
  [ROCm/rocjitsu-test-corpus](https://github.com/ROCm/rocjitsu-test-corpus)
  owns the gfx942, gfx950, gfx1151 and gfx1250 end-to-end HIP programs; the
  gfx1250 program covers tensor DMA, counter capacity, split barriers and LDS
  barrier cells. The
  `rocjitsu-test-corpus` workflow builds them with the corpus HIP toolchain and
  runs each case under the emulator with the `race` plugin enabled.

```bash
# Core detection tests
ctest --test-dir build -R "RaceDetector|IntervalSet"
```

To run the HIP cases locally, follow the corpus's
[race-suite instructions](https://github.com/ROCm/rocjitsu-test-corpus#rocjitsu-race-detector-integration)
and point the wrapper at the rocjitsu build being tested. Set
`ROCJITSU_RACE_CONFIG` to `tests/race-detector/race_test_gfx942_config.json` for gfx942,
`tests/race-detector/race_test_config.json` for gfx950, `configs/gfx1151_8060s.json` for
gfx1151 or `configs/gfx1250_mi455x.json` for gfx1250, using absolute paths from
this source tree. For a manual gfx1151 run, point the corpus command at the 8060S
config in your rocm-systems checkout.

```bash
export ROCJITSU_RACE_CONFIG="$ROCM_SYSTEMS/emulation/rocjitsu/configs/gfx1151_8060s.json"
```

The original
`RaceTest.<target>_<name>` selectors remain available through the corpus's
`--case` option. Shared atomic and FLAT-to-LDS cases use
`RaceTest.vmem_<target>_<name>`, for example
`--case RaceTest.vmem_gfx942_vmcnt_only`. Positive detection controls use the
`_race` suffix.

## Limitations

- **Performance**: rocjitsu emulates GPU execution on the CPU, which is orders
  of magnitude slower than running on actual hardware. Race detection adds
  further overhead on top of emulation. This is a correctness tool, not a
  performance tool — use small inputs and targeted test cases rather than full
  production workloads.

- **Global memory scope**. The optional gfx1250 check matches virtual bytes
  within one dispatch. It covers ordinary VGLOBAL loads and stores from 8
  through 128 bits, including D16 and ADDTID. It skips NV accesses with a
  diagnostic. Other instruction families, block, transpose and monitor
  operations, atomics, virtual aliases, host accesses and other dispatches
  are outside the check. It assumes same-address ordering within a wave.
  Each workgroup may run on a separate WGP, so the detector requires
  cluster visibility even if two happen to share a cache. Synchronization
  via atomic flags, unsupported barriers or other waves' cache operations
  can therefore produce conservative reports.

- **Limited WAW detection**: VGPR WAW covers instruction writes and
  asynchronous memory writes that overlap a pending load. Scalar-register WAW
  covers instruction writes and scalar loads that overlap pending scalar-memory
  destinations. When enabled, LDS WAW is reported under the rules for LDS
  reads. Across waves, a wait followed by a workgroup barrier can order the
  two writes. On gfx1250, acquiring the earlier write through an LDS barrier
  cell also orders them. Within a wave, the earlier LDS access must complete
  or share an ordering class with the later write. Completion-counter
  ordering alone does not establish that order: gfx1250 async loads can write
  LDS out of order even though they decrement `asynccnt` in order (CDNA5 ISA
  10.8). Overlapping lanes within a single instruction are not checked against
  each other. See LDS write-after-write reporting above for the reporting
  policy and the `lds_waw` option.

- **Embedded waits**: the core wait checker applies the VINTERP EXPCNT threshold before
  checking its VGPR sources on GFX11, GFX11.5 and GFX12. A threshold of 7 leaves
  the prior exports pending. An explicit EXPCNT wait and an embedded zero threshold
  both retire them.

- **Tensor DMA scope**: only the LDS side of a transfer is tracked. Its global
  memory accesses are not checked.

- **Async copy scope**: only the LDS side of an async copy is tracked. Its
  global memory accesses are not checked.

- **Async copy LDS alignment**: async copies use their LDS addresses as
  computed. DS instructions have their LDS address aligned in every alignment
  mode except unaligned (CDNA5 ISA 3.3.4.1), but the ISA does not say whether
  async copies follow that rule, so neither the emulator nor the detector
  applies it to them.

- **Barrier signal counts**: a wave acquires the counted signals when its
  `s_get_barrier_state` executes, whether or not it then waits for the result
  and tests the count. A wave that reads the count, ignores it and uses the
  data is reported only if the read ran before the producer's signal, which
  depends on how the simulator interleaves the waves.

- **LDS barrier cells**:
  - A wave acquires a cell's completed phases when it reads the cell, whether
    or not it then tests the phase. A wave that reads a cell, ignores the value
    and uses the data is reported only if the read ran before the phase
    completed, which depends on how the simulator interleaves the waves. The
    same holds for a wave whose `ds_atomic_barrier_arrive_rtn_b64` completes
    the phase and that does not test the returned value: it is reported only
    when another wave arrives last.
  - A handoff orders an operation for other waves only. A wave that polls a
    cell for its own transfer's arrival and then reads its own tile, without
    waiting on the transfer's counter, is reported. Where the phase cannot
    complete without that arrival the program is correct and the report is a
    false positive.
  - Only completed phases are acquired, so a kernel that reads the pending
    count to learn that some arrivals have happened is reported.
  - `tensor_load_to_lds` followed by `ds_atomic_async_barrier_arrive_b64` with
    no `s_wait_tensorcnt` between them is reported when another wave reads the
    tile, and so is an async load followed by a tensor transfer whose
    descriptor arrival is the only handoff. If hardware orders an async arrive
    after tensor transfers, as CDNA5 ISA 11.2.2 and 10.11.3 can be read, those
    reports are false positives (see LDS barrier cells).
  - Only loads and returning atomics acquire. A cell read directly as an
    instruction's LDS operand does not.
  - A cell is remembered for the life of the workgroup. A load of those bytes
    after the kernel reuses them as data still acquires the cell's completed
    phases.
  - Every poll of a cell is an LDS read that stays in the history until the
    other live waves acquire the polling wave's next release, so a wave that
    polls many times between its own releases grows the history by one read
    per poll.
  - The detector takes each arrival, and whether it completed the phase, from
    the simulator, which models one pending-count width (29 bits) of those the
    ISA lists (CDNA5 ISA 11.2.2). An update value with bits at or above that
    width changes the phase field without rolling the count under, and is not
    a completed phase.

- **NULL tensor descriptors and NOP tiles**: like the emulator, the detector
  counts a NULL descriptor (`count = 0`) and a NOP tile (`tile_dim0 = 0`) on
  `tensorcnt`. That is an emulator assumption: hardware behavior for these
  encodings is not established. If hardware does not count them, a nonzero
  `s_wait_tensorcnt` that the detector accepts, or a `tensorcnt` the detector
  considers full, can leave an earlier transfer pending, so a real race would
  go unreported.

- **Conservative DPP/SDWA write masks**: WAW precision depends on the execution
  plugin's instruction-write lane and byte masks. DPP destinations can currently
  report all active lanes, and SDWA preserve-mode destinations can report a full
  dword, so writes to architecturally preserved lanes or bytes may be
  conservatively reported as races.

- **Kernel name resolution**: kernel names in race reports may show as `"?"` if
  symbol information is not available in the code object.

## History

The race detection logic was originally developed as part of **race-emulator**,
a standalone CPU-side GPU assembly emulator that parsed `.s` assembly text
files.

The detection logic is independent of any particular emulation approach — it
operates on abstract memory events (LDS accesses, counter updates,
barrier) regardless of how those events are produced. The emulation part of
race-emulator is no longer under development; rocjitsu is used for emulation.
