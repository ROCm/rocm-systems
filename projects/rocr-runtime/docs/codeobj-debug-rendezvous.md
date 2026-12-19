# Experimental code-object debug rendezvous (Linux x86-64 demo)

This is a debugger-facing experiment, not a stable HSA API or a finalized rocdbgapi protocol.
It has no KFD, broker, archive, socket, LTTng, or HSA tools-table dependency.

## Debugger-facing ABI requiring review

- `inc/amd_hsa_codeobj_debug_event.h`: fixed-width C descriptor, event kinds, bounds, and validation.
- Linux-exported `_amdgpu_codeobj_debug_event(const amd_codeobj_debug_event_t*)` in
  `hsacore.so.def`. An external consumer finds it in target ELF dynsym and places an int3 there.
  On x86-64 SysV its argument is in RDI. The definition uses compiler-specific noinline/noclone or optnone and a descriptor-consuming
  compiler barrier but no shared marker state; binary retention and call sites still need verification.
- For a listed GPU `link_map`, experimental `l_ld` is the target address of immutable snapshot
  metadata (`amd_codeobj_debug_state_t`), not an ELF dynamic section. `l_addr`, `l_name`, `l_next`,
  `l_prev`, `r_debug`, and all legacy layouts are unchanged. A null or magic-invalid `l_ld` is
  legacy-only metadata. Current ROCdbgapi source reads `l_addr`, `l_name`, and `l_next`, not `l_ld`;
  that source inspection is not a substitute for a runtime compatibility test.

The descriptor is 128 bytes on the demo target and includes magic, size, version, kind, flags, a
zero reserved field, sequence, load ID, ROCr agent/executable/loaded-object handles, target URI
address and explicit length, target ELF address and size, load delta, and loaded base/size. Agent
identity comes from the ROCr agent handle, never a VMID. URI reads are capped at 16 MiB and ELF
reads at 1 TiB; collectors impose their own smaller limits and use checked address addition. Exactly one
loaded segment enables `FLAG_LOAD_RANGE`; other segment counts leave legacy `l_addr` and all range
fields zero rather than calling the single-segment accessors.

## Exactly one per-object order

`LOAD -> optional PUBLISH -> UNLOAD`.

- A failed load has ID 0 and no LOAD, published state, PUBLISH, or UNLOAD. AIE takes its separate
  existing path and emits none of these events.
- Successful GPU `LoadCodeObject` initializes URI/`l_addr`, then the persistent descriptor and
  `l_ld`, after every load failure point and before returning. LOAD occurs before legacy insertion.
  It does not skip or emulate loader work.
- Successful `FreezeExecutable` performs the existing RT_ADD/list/RT_CONSISTENT sequence first,
  then emits at most one PUBLISH per successfully loaded object before returning. PUBLISH means
  the entry is already visible in the legacy list with complete `l_ld` state. Failed or repeated
  failed freeze emits no PUBLISH; LOAD followed by failed freeze and later UNLOAD is legal.
- `DestroyExecutable` emits UNLOAD before unlink/free of `l_name` and before executable teardown.
  Unfrozen destruction may emit UNLOAD without PUBLISH. Once unlink/unload completes, the owning
  object reclaims state and must not emit a second unload. Zeroing state is not itself a reader
  synchronization mechanism.
- `Loader::Destroy`, runtime teardown, and process exit invalidate the session. They are not clean
  per-object unload sequences; teardown suppresses these demo unload callbacks.

LOAD gives an ordinary executable-lifecycle observation point before subsequent dispatch. It does
not claim coverage of internal/bypass kernels or every possible dispatch mechanism.

## Marker and data lifetime

Every event is a fully initialized stack copy of persistent state at marker entry. The descriptor
and URI remain valid until the marker returns. An external collector must synchronously copy the
descriptor, URI, and any available ELF before resuming and must retain no target pointers.

LOAD's `FLAG_ELF` means the original, unrelocated input ELF is readable for the entire marker stop.
This includes substitute-file bytes whose backing may be function-local. It is not relocated device
memory. PUBLISH, UNLOAD, and STATE do not guarantee original ELF readability: their ELF address is
zero and `FLAG_ELF` is clear, while the original ELF size remains as metadata.

Persistent storage belongs to `LoadedCodeObjectImpl`. It is initialized before the entry can be
linked and immutable while published. STATE is the attach representation of published entries;
loaded-but-unfrozen objects are not in the baseline. Reclamation follows the unlink/event path
under the existing lifecycle, not just a memset.

## Locks, concurrency, and counters

No locks or ptrace calls are added to ROCr. Successful load emits while holding that executable's
writer lock. Freeze/list insertion/PUBLISH and frozen destroy/unlink/UNLOAD occur while holding the
existing loader writer lock; legacy fences and `r_state` operations are unchanged. These intentional
marker stops therefore occur with existing locks held and an external consumer must not call back
into ROCr. Loads for different executables can be concurrent: event descriptors are stack-local and
only the ID/sequence allocators are shared.

All shared counters use default sequentially consistent atomics. Load IDs are process-library-lifetime
nonzero values, survive runtime reinitialization without reuse, and are the sole object-correlation
key; pointer/handle reuse is not identity. On 64-bit exhaustion the allocator never wraps: ROCr emits
GAP and disables strong per-object tracking for subsequent loads. Sequence is only an allocation
label, not marker-arrival order, snapshot order, or a replay watermark. Sequence gaps are legal;
it wraps modulo 2^64 skipping zero without affecting load-ID correctness.

## Attach and gap rules

A strong live-at-attach session requires this order:

1. Stop all threads and arm the dedicated marker before reading the baseline.
2. Require `r_state == RT_CONSISTENT` and no thread inside a marker/list mutation. Otherwise reject
   or retry as ambiguous; do not claim a complete snapshot.
3. Copy the legacy list while all-stopped. For each entry, validate descriptor magic/size/version/
   reserved/flags and independently bounded URI/ELF ranges before using `l_ld` as STATE. Copy
   `uri_length + 1` bytes with checked addition and require no NUL before the final terminator.
4. Resume only with event handling armed. Reconcile baseline, LOAD, and PUBLISH by upserting the same
   `load_id`. PUBLISH closes the window where LOAD preceded attach but Freeze follows attach.
5. Unknown UNLOAD, GAP, contradictory identity, or another ambiguous pre-baseline object invalidates
   the session explicitly. Never silently drop it or present the result as complete.

Null or bad-magic `l_ld` falls back to legacy URI/`l_addr` only and cannot participate in strong
load-ID claims. A matching magic followed by truncation, read failure, or malformed state is an
error/GAP, not rich state or silent legacy fallback. This demo has no separate registry.

## Verification scope and failing-first checks

The CPU tests compile the production helper and actual production marker, but use synthetic loaded
objects. The ptrace test proves external int3 handling, RDI descriptor reads, bounded metadata/ELF
copies before resume, an already-published baseline, LOAD-before-attach/PUBLISH-after upsert,
load/unload ordering, legacy-marker separation, bad-magic and null-`l_ld` fallback, and
ambiguous-attach rejection. It does **not** run HSA `LoadCodeObject`, `FreezeExecutable`, dispatch,
or destroy.

`codeobj_debug_gpu_test` is a separate manual real-HSA event-target draft. Its CMake build
regenerates a tiny gfx1201 OpenCL fixture with ROCm Clang (no binary is checked in). It covers real
load/freeze/destroy, marker arming between LOAD and PUBLISH, an unfrozen LOAD/UNLOAD pair, and
reader/FD teardown in executable -> reader -> FD order. It has only been compile-checked here.

**codrd-ptrace-e2e is incomplete and must not be run yet.** The real-HSA target also has no real
`r_debug` snapshot verification; rich snapshot coverage is synthetic only. Its expected six legacy
hits preserve the existing DELETE/CONSISTENT pair for every destroy, including unfrozen executables.

**Named validation gap:** the real-HSA target currently controls only the main pid and is not valid
as an all-stop or concurrent-marker test with ROCr async threads. It is deliberately not registered
with CTest. Before GPU execution, enumerate and seize every `/proc/<pid>/task` thread (including new
threads), interrupt/stop the whole group for baselines, and prevent every other thread from executing
the marker while int3 is removed for single-step. Add a concurrent-marker case at that time. Current
all-stop claims are limited to the synthetic child, which is single-threaded by construction.

A baseline checkout lacks the new files, which is only a missing-capability check. The executed
behavior mutation changed `state->magic` to zero in `loader/codeobj_debug_event.hpp` and made four
helper/consumer/ptrace tests fail. It does not prove production call-site placement, unload-before-
free, or shared-library retention. After a shared-library build, record baseline-vs-modified A/B and
separate placement, unload-order, and export-retention mutations instead of reusing this evidence.

Builder follow-up:

- Build `libhsa-runtime64.so`; inspect dynsym/version, visibility, and disassembly for the dedicated
  marker and every LOAD/PUBLISH/UNLOAD call. Confirm the argument is the stack descriptor in RDI.
- After implementing the all-thread control above, run
  `codeobj_debug_gpu_test <build-dir>/codeobj_debug_gfx1201.hsaco` on gfx1201 with the modified
  runtime selected. Extend it for ordinary dispatch, two agents where available, and failed load/
  freeze. Verify failed loads and AIE emit no per-object events. Runtime teardown/reinitialization,
  dispatch, and multi-agent coverage also remain post-demo gaps.
- Run an existing rocdbgapi compatibility check for load/freeze/destroy. The current claim is only
  **no additional legacy notifications**, not full compatibility merely because `r_brk` is unchanged.
- Test directly from the build tree, selecting the exact built runtime with `LD_LIBRARY_PATH` (and
  confirming it with `dladdr`/`ldd`); no installation is authorized. Do not mistake the synthetic
  test's exported executable symbol for validation of the shared-library export.
