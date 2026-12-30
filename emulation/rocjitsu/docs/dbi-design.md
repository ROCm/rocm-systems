# DBI Design Document

## Overview

The Dynamic Binary Instrumentation (DBI) system rewrites AMDGPU HSA code objects
before they are loaded into device memory, to inject code at chosen
anchor instructions. ConSan loads DBI-patched objects through its HSA tools
plugin (`HSA_TOOLS_LIB=libhsa_consan.so`) in simulator and physical-GPU runs.
DBI itself is target-agnostic at the layer boundary; most per-ISA differences
are confined to the instruction/spill builders and decoder, but a few arch
predicates (`max_scratch_offset_bytes`, `arch_has_accvgpr`,
`arch_has_unified_vgpr_allocation`) live in the orchestrator.

This document describes the DBI subsystem as implemented. The instrumentor can
replace a complete instruction through a trampoline, insert an inline nop through a
trampoline, or call a verified, copied probe body. Calls pass explicit
arguments, preserve guest state, and share one body across sites. Before-placement,
callable `AfterInst`, and callable kernel entry/exit observations are supported,
subject to the [admission contract](#key-design-constraint). Block boundaries
remain reserved. Existing scratch spills coexist with an
explicit register-growth policy that uses disjoint register backups. The shared
code-object layer updates the resource note and descriptor together. General HWREG/MODE preservation, scratch enablement
from zero, arbitrary composed instrumentation, and streaming transport remain
future work. ConSan exercises the shared callable path across its
seven target/wave modes; hardware and simulator coverage must be distinguished.

---

## Architecture

```text
┌──────────────────────────────────────────────────────────────────────────┐
│  Instrumentor                                                            │
│  Queue observation / replacement / probe + replacement                   │
│                                                                          │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │ Source admission + operation resolution                            │  │
│  │ Observation / replacement checks bound to the original source      │  │
│  └────────────────────────────────────────────────────────────────────┘  │
│                                     │                                    │
│                                     v                                    │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │ Analysis when required by observations / probes / register growth  │  │
│  │ Replacements: private effective guest + fresh CFG/liveness         │  │
│  └────────────────────────────────────────────────────────────────────┘  │
│                                     │                                    │
│                                     v                                    │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │ Shared trampoline planning / TrampolineBuilder                     │  │
│  │ Observation: relocate original; replacement: emit supplied body    │  │
│  │ Optional probe runs before the guest body                          │  │
│  └────────────────────────────────────────────────────────────────────┘  │
│                                     │                                    │
│                                     v                                    │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │ CheckedTextEdits                                                   │  │
│  │ Validate the full anchor batch; apply source edits atomically      │  │
│  └────────────────────────────────────────────────────────────────────┘  │
│                                     │                                    │
│                                     v                                    │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │ ELF layout / CodeObjectPatcher                                     │  │
│  │ Append local cave; replace_text(); update resources                │  │
│  └────────────────────────────────────────────────────────────────────┘  │
│                                                                          │
│  Publish ELF bytes + sites only after every stage succeeds               │
└──────────────────────────────────────────────────────────────────────────┘
```

The orchestrator owns the multi-stage pipeline. It builds a private candidate and publishes ELF bytes and site maps only after validation, code emission, layout, and resource updates succeed. A late failure (e.g. branch-range overflow) returns diagnostics without publishing a partial image.

---

## Instrumentor

**Files:** `code/patch/instrumentor.h`, `code/patch/instrumentor.cpp`

The Instrumentor is the top-level orchestrator. Callers queue `InstrumentationPoint`s and invoke `patch()`. Observations and replacements share trampoline layout, checked anchor writes and final ELF emission. Replacements omit the original instruction and execute their supplied body after an optional probe.

### Pipeline stages

```
InstrumentationPoint        -- source offset + operation-specific payload
      |  validate_points()
      v
ResolvedInstrumentationSite -- one validated anchor + snapshot of the
      |                        original bytes (captured before mutation)
      |  private replacement layout for fresh analysis when needed
      |  shared planning and TrampolineBuilder emission
      v
(preflight: per-site plan + built bytes, accumulated locally)
      |  shared checked-edit batch on original text
      |  append probes/stub/trampolines, then replace_text()
      |  (KernelEntry callbacks retarget only the entry-stub branch)
      v
InstrumentedCodeObject      -- patch(): patched ELF + diagnostics
InstrumentedCodeObjectDebug -- patch_with_debug_summaries(): same result
                               + per-site InstrumentationPatch (test/debug)
```

### Responsibilities

ConSan uses this orchestrator for its compiled probe calls. See
[Extending ConSan](consan.md#extending-consan) for the ownership boundary and
current limits.

- Source-derived decoding: a concrete ELF target selects its concrete decoder features; recognized legacy ELF identities retain the existing architecture policy, and an unknown machine uses the caller architecture. Both operation paths use the same decoder selection; a conflicting known architecture is rejected. Observational CFG construction is lazy and uses `BasicBlock::build`; replacement-only validation needs full-text structural facts. Sized RDNA4 function alignment additionally requires original CFG qualification; liveness remains optional.
- `validate_points()` resolves each operation through its own admission path. Observations use `validate_anchor()` for per-site eligibility; final encoded-batch references and layout are checked during `patch()`. Replacements validate expected bytes, complete extents, references, clauses, and replacement encoding. Any failure empties `sites` and reports diagnostics in `errors`; source-facts and structural replacement failures also expose `edit_error` with a category and text-relative offset. Malformed requests or unsupported options use `errors` only, without an `edit_error`.
- `patch()` preflights the entire batch before changing the private writer. Both operations build trampolines and commit their original-text anchor replacements together through the checked backend. `KernelEntry` callbacks retarget the entry-stub branch without adding original-text edits. The orchestrator appends copied probe bodies, the entry stub, and trampolines, then grows the section in one `CodeObjectPatcher::replace_text()` call. The shared pipeline returns ELF bytes, diagnostics, production site maps and any planned probe resources.
- `patch_with_debug_summaries()` is a test/debug entry point returning `InstrumentedCodeObjectDebug` (extends `InstrumentedCodeObject` with per-site `InstrumentationPatch` summaries — schema unstable; production callers use `patch()` and its `InstrumentedSite` maps).
- Single-attempt: both entry points share one budget. After `patched_ = true`, subsequent calls return a fatal error. Recoverable errors require constructing a new Instrumentor.

### Current scope

- Multiple queued `InstrumentationPoint`s per `patch()` call are supported; sites sharing the same `(probe_obj, probe_symbol)` reuse one copied probe body, and a site whose declared argument count, argument sources, or mask policy disagrees with the first declaration of that probe is rejected. All-or-nothing: any per-site failure fails the whole patch.
- Single `.text` section (multi-text is fatal).
- `ReplaceWithInst` omits one complete 4/8/12-byte source instruction and executes an independently sized replacement sequence in its trampoline, including empty deletion. `BeforeInst` relocates an ordinary anchor. Callable `AfterInst` relocates the same supported anchors and observes their resulting state. Callable sites follow the [admission contract](#key-design-constraint). Callable `KernelEntry` runs once through the descriptor stub and composes before a before-site on the original entry. The stub returns to the original entry instruction in place, so `KernelEntry` supports decoded entry instructions wider than the ordinary 4/8-byte relocation limit. Callable `KernelExit` runs before `s_endpgm` without a return branch. CDNA5 also admits an exact terminal `MSG_DEALLOC_VGPRS`/`s_endpgm` bundle, replayed contiguously after the callback. Other kinds are rejected.
- Replacement and observation requests share a batch. A replacement can carry its callable probe directly or coalesce one same-site callable BeforeInst. Probe analysis reflects all replacements in the batch; pristine CFG/liveness cannot be reused for the changed guest program.
- For observational points, `probe_obj` + `probe_symbol` are **consumed**: set both to request a probe-call trampoline, or leave both empty for the inline nop. Setting only one is fatal.
- `filter_flags` is still a reserved milestone guardrail; a non-default value is fatal until it gains a real consumer. `force_full_exec` is consumed by callable points (see [Mask policy](#mask-policy)); points without a probe reject it because they have no call envelope whose mask could be widened.
- Probe calls require the probe body to read no register its ABI does not supply (`analyze_probe_live_ins`, see [Probe live-ins](#probe-live-ins)). Under `AmdGpuFuncReturnS30S31` that is the link pair plus the declared argument VGPRs; any other input is fatal.
- Callable probes reject code objects containing decoded guest `s_movrel*` instructions because liveness does not model M0-displaced SGPR accesses. This check includes unreachable blocks and other kernels. Inline-nop instrumentation without register growth remains supported.
- Callable probes also require complete VGPR usage on the effective guest. Relative moves/swaps and potentially enabled GPR indexing are rejected because their runtime-selected registers are absent from ordinary def/use. This includes access introduced by replacement bodies; removing the only indirect access remains permitted. Pure replacement without register growth does not require this analysis.
- Probe calls may pass 32-bit arguments via `InstrumentationPoint::probe_args`, delivered in VGPRs from `v0`. Each names a `ProbeArgSource`: a build-time constant, an anchor VGPR, a dword of the anchor `EXEC` mask, a dword of the framework's entry storage, or an SGPR, TTMP, or lane-zero VGPR snapshot captured once at guest entry after wrapper restoration. The two snapshot slots share a bounded reservation; source class and index identify each value. Original allocation and enabled hardware-input bounds apply even when instrumentation grows the register file. The count and the sources are declared by the caller and verified against the body; see [Probe arguments](#probe-arguments).
- Probe calls require the probe's link pair (`s[30:31]` for `rj_nop_probe`) to be within the kernel's SGPR allocation (`kernel_sgpr_count`) and any chosen scratch/special-state temps to be below `ordinary_sgpr_bound` of it; allocation growth requires explicit original metadata counts and a supported resource note (see [Probe-call register requirement](#instrumentation-flow-probe-call)).
- Register spilling is enabled for `spill_set = live_at_anchor ∩ (probe_clobbers ∪ builder_clobbers)`. The orchestrator scans the kernel descriptor (`scan_kernel_descriptors`), builds one `SpillManager` from its `private_segment_fixed_size`, splits the spill set by class, and calls `plan_vgpr_spills` / `plan_sgpr_spills` / `plan_acc_spills`. Spilling is gated per-arch by `max_scratch_offset_bytes()` (returns 0 ⇒ arch has no scratch emitter ⇒ unsupported) and by those fail-closed helpers; there is no `SpillPolicy` enum. A kernel with zero scratch, more than one kernel, an over-offset-cap slot, a probe that clobbers FLAT_SCRATCH, or (for SGPR spills) no dead bridge VGPR within the kernel's VGPR allocation fails closed.

### Instruction replacement

Set `InstrumentationPoint::kind` to `ReplaceWithInst` and provide an
`InstructionReplacement`. Expected bytes identify one complete 4/8/12-byte source
instruction. Replacement bytes are a separately sized sequence of complete
instructions; an empty sequence deletes the original operation. The source
instruction is never replayed. Each request builds an ordinary trampoline and
patches the source extent with a branch plus NOP padding. This implementation has
no direct in-place replacement fast path.

```text
source anchor:        branch to cave; padding NOPs as needed
replacement cave:     [optional probe envelope] [replacement instructions] [return]
empty deletion:       [optional probe envelope] [return]
terminal replacement: [optional probe envelope] [replacement ending in s_endpgm]
```

The body moves to a cave. PC-dependent branch/call/getpc forms and clauses are
rejected rather than copied with changed PC semantics. A final `s_endpgm` ends the
body without a return branch; other terminators or instructions after termination
are rejected. A nonterminal body requires a decoded source continuation after the
original extent. A byte inside `.text` that is linker padding is not a valid
continuation. The omitted source instruction need not be relocatable, but source
admission still enforces the missing-reference metadata guards below.

Source admission validates expected bytes, bounds/overflow, physical overlap,
one complete source extent, clause membership, and collected incoming references.
References include direct branches in `.text`, symbol starts/ends, supported raw
relocation destinations and descriptor entries. Interior references reject the
batch; boundary references
remain permitted. Known `s_cbranch_cdbg*`, `s_subvector_loop_begin`, and
`s_subvector_loop_end` forms without destination metadata reject source admission;
the same forms cannot be emitted as replacement payloads without relocation
support. Adding complete branch metadata remains separate work. Computed
PC-relative addresses remain outside this collected-reference proof. Payload
decoding uses the source's concrete decoder, including variants.

Replacement facts retain the shared source-admission proof, while each batch
still checks its edited PT_LOAD file ranges; see [Checked edits](#checked-edits-codepatchchecked_text_editsh).

Replacement batches reject retained `s_getpc_b64` / `s_get_pc_i64` when growth
moves allocated storage or consumes a loaded file/zero-fill tail. Linked address
constants are not yet relocated. This conservative restriction includes cases
whose actual target stays fixed while unrelated metadata moves. Removing every
source getpc in the batch remains permitted. The check uses immutable source
facts across queries and forks; this movement guard does not require liveness.

Retained direct branches are checked against storage moved by growth,
including allocated sections and unsectioned loaded tails. A batch that changes
the distance between a retained edge's source and destination is rejected
before publishing ELF bytes or sites. Edges whose
source and target both stay fixed or move together remain supported. Only edges
removed from `.text` by the batch are excluded. `.text` is the only executable
section and no loader write lands in it (see
[ELF layout assumptions](#elf-layout-assumptions)), so these checks decode
`.text` alone. They reuse the boundary index's checked destination arithmetic
and shared source-facts lifetime across queries and forks.

DBI assumes valid execution never falls through the end of `.text`, and does
not preserve a program that does. It places one `s_endpgm` at the old end of
`.text`, ahead of everything it appends (probe bodies, the entry stub and the
trampolines), so a wave that falls off the original code, through the
compiler's code-end padding or out of a trampoline that returns to the old end,
ends there instead of running instrumentation. Branches into the appended code
target offsets past the guard. A replacement batch therefore
accepts the implicit fallthrough off the old end. A retained direct branch to
the old end is still refused, and `RewritableCodeObject::verify()` still
refuses a relocation value or a kernel descriptor entry there. The guard takes
one word ahead of the appended code, so the largest `.text` whose trampolines
and entry stub stay within `s_branch` range shrinks by one word. The entry
stub keeps its entry's residue modulo 256, so that word moves it by 0 or 256
bytes.

A replacement point can carry the normal callable-probe fields; its probe runs
before the replacement body. One separate callable `BeforeInst` at the same offset
can also coalesce with the replacement in either queue order. Multiple replacements,
multiple probes for one replacement, and other conflicting duplicates reject.
Distinct observation and replacement sites share one atomic batch. The normal
probe ABI, resource, scratch and wrapper gates apply when a probe is requested;
a pure replacement needs no probe or liveness.
Replacement batches with callable probes reject effective CFGs with missing
successors or indirect/call-return flows that the current liveness scope does not
model. This check follows the private replacement layout, so removing an unsafe
edge can make a batch admissible. Probe-free replacements retain their existing
structural and growth checks. The callable-probe MOVREL check also runs on the
effective guest blocks, including relative SGPR accesses introduced only by
replacement bodies. Replacement batches with probes and queues observing
`AnchorVgpr` require complete physical VGPR usage in the effective guest.
Other observation queues retain their per-site MODE checks and the additional
patch-time physical-usage requirement for `AfterInst`.

Before probe planning, all replacements are laid out privately using the same
TrampolineBuilder and CodeObjectPatcher used for final output. Fresh CFG/liveness
is built from this effective guest program, not the pristine instructions. This
also handles a replacement at another site removing a definition that would
otherwise hide a live value from an earlier probe. PC-independent replacement
bodies make this probe-free analysis layout semantically equivalent to the final
probe-bearing layout. No second Instrumentor pass or intermediate published ELF
is used. The analysis code object owns its bytes; its temporary patcher is discarded.
Site validation and source attribution decode the pristine instruction at its
original boundary, including a KernelEntry shared with a replacement. Liveness
and probe planning use the effective CFG at that source offset.

Every final anchor batch is preflighted before private text writes. The common
emitter appends probes, entry stub and trampolines, then grows `.text` through
`CodeObjectPatcher::replace_text()`. Failure publishes neither ELF bytes nor sites.
`InstrumentationPatch` is present for replacement sites too. In `InstrumentedSite`,
`original_offset/original_size` describe the source extent; `guest_offset/guest_size`
describe the effective replacement sequence in the cave (zero size for deletion).
The preceding `instrumentation_offset/instrumentation_size` range describes the
probe envelope and is empty for pure replacement. Return branches follow the guest.

`instruction_boundaries(error)` exposes a borrowed read-only pristine full-text
index. Cold gap-free sources use linear decoding; sized RDNA4 function alignment
is qualified through the original CFG first. Private `SourceTextFacts` owns the
index and collected reference values; no mutable decoder, writer, CFG or liveness
is shared.
`fork(error)` retains those facts for the exact same source/architecture/options
while creating an empty queue and independent patch budget. A child can outlive its
parent, but the immutable, unmoved source **code object** must outlive all forks.
A borrowed index must not outlive the last sharing Instrumentor or the source.
`AmdGpuCodeObject` itself copies its constructor input; Instrumentor borrows that
owning object, not the caller's original input buffer.

Facts reuse does not bypass any batch's expected-byte or source-reference checks.
For later processing of an emitted mutant, create a new code object and analyze its
emitted bytes afresh; pristine facts cannot be attached to a different source.

### Key design constraint

Explicit `InstrumentationOptions::entries` requests plan each selected descriptor's
reachable code, register preservation, bootstrap and resource changes separately,
then commit one combined original-text edit transaction. Every selected or native
entry must have a closed, disjoint scope. Explicit-entry requests support
observations; combining them with `ReplaceWithInst` is rejected because a
replacement could invalidate ownership proved from the original CFG. Replacement
requests without explicit entries retain their existing support.
Kernarg-preloaded siblings are rejected:
their additional firmware entry is outside this bounded ownership model. Validation
records retain caller insertion order, including a `KernelEntry` callback and an
ordinary point sharing the same source offset.

Explicit-entry requests require `.text` to be the sole allocated executable
section, including unmaterialized executable ranges. Otherwise native code
outside the decoded CFG could enter a selected scope without its dispatch
bootstrap or resource allocation.

Descriptor ownership also requires a complete symbol inventory: weak `.kd`
definitions and distinct names aliasing one descriptor are rejected before
planning. Identical name/location records in `.symtab` and `.dynsym` remain
valid. Program-path terminators, including ROCr's non-returning `s_trap 2`, end
the ownership scope. Other unknown PC-writing branch targets are rejected for
native siblings even when only a `KernelEntry` callback is requested.

For explicit requests, look up `InstrumentedCodeObject::entries` by
`InstrumentedEntry::original_descriptor_offset` and read that entry's `resources`,
including `kernarg_bytes` for its wrapper size. Entries are sorted by original
descriptor offset, independently of request order. The top-level `resources`
field is zero on this path, including a single selected entry.

Callable `AfterInst` requires an ordinary relocatable anchor and a supported
post-anchor state. Pre-anchor liveness alone cannot justify a callback after
the instruction; addressing and storage must be valid at the observation point.

| Requirement | Current admission boundary |
|---|---|
| Register addressing | The anchor must preserve VGPR bank selection. GPR indexing and VSKIP must be proven disabled where the ISA supports them; unproven state is rejected. |
| Register usage | Before preservation planning, `AfterInst` requires enumerable physical VGPR accesses and liveness propagated across resolved guest calls and returns, including recognized computed jumps to kernel entries. Relative or GPR-indexed usage is rejected. |
| Allocated storage | Every kernel that can reach the site must use static VGPR allocation. Admission also rejects `AfterInst` at or after an unproven `s_alloc_vgpr` or VGPR/scratch release. |
| Register hazards | Default callable `AfterInst` rejects code objects containing MFMA/SMFMAC or CDNA5 matrix/TRANS producers. The explicit `Cdna5CallableSpacing::ConservativeKnownProducers` policy admits dense `v_wmma_f32_16x16x32_f16` and decoded TRANS producers by emitting eight full-mask `v_nop`s before every envelope VGPR access, including backups and argument copies. Other matrix families remain rejected; direct producer `AfterInst` anchors retain their stricter gate. |
| Instruction order | Callable `AfterInst` rejects CDNA5 code objects containing packed permutes that require an immediate safe VALU follower. Moving either the permute or its follower can break that adjacency. |

Inherited GPR indexing, VSKIP, and storage availability also constrain callable
`BeforeInst` and `KernelExit` observations on targets that support those states.
On RDNA4 and CDNA5, a dynamic wave can start with fewer VGPRs than its
descriptor declares. Growing that count cannot guarantee registers for either
the probe body or its save and restore instructions. Callable `BeforeInst`,
`AfterInst`, and `KernelExit` sites must therefore be unreachable from dynamic
dispatches. An unresolved successor in a dynamic kernel excludes those sites
throughout the code object. `KernelEntry` checks its own dispatch descriptor
for static allocation because guest backedges bypass the entry stub.

For one direct call into a uniquely sized local function with a single returning
block, callable-state analysis propagates the caller's MODE and storage state to
the callee. The return must preserve the saved PC. On gfx1250 the helper must
also preserve VGPR banks, and liveness must establish zero banks at every probe.

The callable-state analysis follows resolved branches in a leaf helper when
every path leaves the state under analysis unchanged and returns through the
original ordinary SGPR pair. A numeric pair in the allocated special-register
tail can alias VCC or FLAT_SCRATCH. For such a pair, only nops may precede
the return or the recognized PC adjustment back to a kernel entry. A branch
or dispatch that bypasses the call, a cycle, or a nested call prevents this
leaf-helper proof. The separate closed-text MODE analysis can follow nested
calls. For a helper that adjusts its caller's return PC, every caller must
supply a continuation that the adjustment maps to a kernel entry.

The CDNA5 spacing policy addresses guest producer dependencies on entry to
an envelope. Copied probes remain free of matrix and TRANS producers, so they
introduce no corresponding co-execution dependency on return. Ordinary register
moves use hardware dependency resolution; scratch fills retain their explicit
completion waits. ConSan resumes the original LDS or completing barrier anchor
and preserves its later guest waits and arithmetic. It does not insert a callback
at a WMMA instruction.

The historical default `BeforeInst`/`KernelExit` path does not establish general
CDNA5 matrix/TRANS spacing. Clients retaining that default must qualify their observation points
independently. Both ConSan native-LDS and execution-trace lowering opt into the
bounded policy on CDNA5; unknown matrix families remain compilation failures.

Independent of placement, copied probes on CDNA1–4 must not enable VSKIP:
the envelope uses vector instructions for restoration, even with `force_full_exec`.
Copied probes also reject MFMA/SMFMAC and CDNA5 matrix/transcendental producers
until their completion before restoration can be proven, including padded bodies.
These checks do not provide general hazard scheduling or prove readiness at
arbitrary later observation points.

ISA-specific recognition and control-flow proof details belong to the
[Instrumentor implementation](../lib/rocjitsu/src/rocjitsu/code/patch/instrumentor.cpp)
and its [admission tests](../tests/patch/instrumentor_test.cpp).
For CDNA5 spacing requirements, see the
[ISA reference](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna5-instruction-set-architecture.pdf),
sections 5.7.2 and 7.12.1.

The Instrumentor knows about milestones; the TrampolineBuilder and CodeObjectPatcher do not. Milestone-scoped restrictions live at the orchestrator boundary: reserved-field rejections in `validate_anchor()`, the `validate_inline_nop_plan()` shape check on the inline-nop path, the arch/scratch spill gating on the probe-call path (`max_scratch_offset_bytes` + the fail-closed `plan_*_spills` helpers, plus the single-kernel and nonzero-scratch checks), the mixed-wave-size refusal of probe calls, the probe live-in gate in `resolve_points()`, and the multi-text rejection at the top of `patch()`. The builder accepts any well-formed plan and the patcher accepts any well-formed mutation request.

---

## TrampolineBuilder

**Files:** `code/patch/trampoline_builder.h`, `code/patch/trampoline_builder.cpp`

Generic byte emitter. Takes a `TrampolinePlan` and returns `TrampolineBytes` (see [Data Types](#data-types)). Knows nothing about `InstrumentationPoint`s or milestones. It emits supplied inline items, optional original replay and an optional return. Observation plans use an inline nop or a probe-call envelope preceding or following the relocated original; replacement plans omit the original and retain their supplied `after_items` body, including empty deletion. `plan_probe_call()` selects the link/target SGPR pairs, the SCC temp, and any special-state (EXEC/VCC/M0) and SGPR-bridge temps, and reports `builder_clobbers`; `emit_probe_call()` lowers the chosen plan to bytes.

The low-level `probe_after_original` plan option places the relocated instruction
before its callable envelope. It defaults to false; the Instrumentor selects it
for callable `AfterInst` requests. A caller selecting this layout must supply
preservation requirements for the state after the instruction, including its
definitions; the builder does not compute liveness. An emitted original must
fall through into the envelope, so a branch or terminator is not a valid choice
for this placement. The caller must also resolve the original's software-managed
register hazards before the envelope reads its results (including spill stores)
or overwrites registers with pending source reads (including dead-register temps).
For example, an MFMA result spilled by the envelope can require instruction
spacing that the envelope's load drain does not establish. Live-after preservation
alone does not establish readiness. The builder neither validates these
obligations nor inserts anchor-specific hazard spacing.

For callable `AfterInst`, the call-target displacement accounts for the full
`original_size` of the instruction emitted before the call envelope. With the
original omitted, both placements emit the envelope at the trampoline start and
call the same probe body, with identical bytes and attribution offsets. `original_byte_offset`
then names the replacement body when present, or the return branch/end of the
trampoline for empty deletion.
`TrampolineBytes` reports the call envelope's offset and size separately from the
guest instruction and resume branch, allowing the Instrumentor to attribute
emitted bytes without deriving their range from a particular layout.

The caller supplies the `preserve_exec`, `preserve_vcc`, and `preserve_m0` inputs. `plan_probe_call()` reserves an EXEC temp when `preserve_exec || needs_full_mask`; VCC and M0 temps follow their respective inputs. The full-mask window is required for spills, argument writes, or `force_full_exec`. The builder allocates a dead SGPR pair for each saved EXEC/VCC and a single dead SGPR for saved M0; the caller's production decisions are described in [Special state](#special-state-preservation).

The probe-call envelope, in emit order, is: an in-flight-load drain; the special-state saves (`s_mov` EXEC/VCC into dead SGPR pairs, M0 into a dead SGPR); the **spill prologue** (see below); the argument writes; the guest-mask restore; the SCC save; the `s_getpc_b64` + 64-bit add chain that materializes the copied probe body's address; `s_swappc_b64` to it; then after the call a `build_wait_all_loads_complete()` drain (so the probe's own in-flight loads finish before state restoration and before the guest resumes), the SCC restore, the **spill epilogue**, and the special-state restores. The default layout places this envelope before the relocated original; `probe_after_original` places it after the original. Saves and restores protect the state at the selected observation point. For replacement, restoration completes before the supplied replacement body executes.

On gfx1100, both boundaries also wait for pending VALU destinations before
the envelope reads or restores registers.

For `AfterInst`, the Instrumentor includes the original instruction's definitions
in the preservation set so the callback observes and preserves the instruction's
results.

### Spill bracket

`build_spill_bracket()` produces the prologue (saves) and epilogue (restores) that wrap the call:

- **VGPRs** — a direct `build_scratch_store_dword` in the prologue, `build_scratch_load_dword` in the epilogue.
- **AccVGPRs** — the same builders with `acc=true` (CDNA scratch `acc` bit), addressing the accumulator file directly; no bridge. CDNA-only.
- **SGPRs** — bridged through one VGPR (`plan.spill_bridge_vgpr`): `v_writelane` then a scratch store in the prologue; a scratch load, load-wait, then `v_readlane` in the epilogue. The single bridge is reused, so each SGPR restore is its own load/wait/readlane. The bracket also reports how many instructions its epilogue runs after the last `v_readlane`, which `emit_probe_call` counts toward the GFX9 wait states the restore needs (see [Instrumentation Flow (probe-call)](#instrumentation-flow-probe-call)).
- **Waits/drains** — `build_wait_stores_complete` drains the stores before the call (a WAR guard on the source registers, and on RDNA4 orders each store ahead of its reload, since RDNA4 tracks stores on STORECNT which `s_wait_loadcnt` misses); `build_wait_loads_complete` guards the reloads. The in-flight-load drains that bracket the whole envelope are emitted by `emit_probe_call` (so they also cover no-spill sites), not by the bracket.
- **EXEC full-mask** — when the site spills, passes arguments, or requests `force_full_exec`, `emit_probe_call` forces `EXEC = -1` around the spill store and load so lanes inactive at the anchor still round-trip, restoring the anchor mask before the `s_swappc` (so the probe runs under the real mask) and re-widening before the reloads. Under `force_full_exec` the pre-call restore is dropped and the window stays open across the call.

Per-arch specifics (scratch encodings, waitcnt split) live in `code/builders/spill_builders.h`; the bracket logic itself is arch-generic.

### What it handles

- Encoding the forward `s_branch` that goes into the anchor slot, pointing at the trampoline's first word.
- Emitting the trampoline body in order: `before_items` (each an `InlineAsmItem` containing one or more pre-encoded words), then the original instruction words when `emit_original`, then `after_items`. A return `s_branch` to `return_target` follows only when `returns_to_kernel`; nonterminal replacement uses `anchor_offset + original_size`, while terminal bodies omit the return.
- Plan well-formedness: `original_size` is nonzero and dword-aligned, and `original_words.size() * sizeof(uint32_t) == original_size`. Replay and anchor splices accept complete 4/8/12-byte instructions. Emitted branches must fit SOPP `simm16`. Source splices fill any bytes after the forward branch with NOPs.
- Architecture awareness — SOPP encoding format is uniform across AMDGPU but opcodes differ (e.g. `s_branch` is opcode 2 on GFX9/CDNA, opcode 32 on GFX12/RDNA4). All opcode selection goes through `instruction_builder.h` helpers.

### What it does NOT handle

- Validating the *intent* of the plan (e.g. that it's a canonical inline-nop body). That's the orchestrator's `validate_inline_nop_plan()` job.
- Choosing the trampoline offset — the caller picks `trampoline_offset` in the plan.
- Mutating any ELF state — output is just bytes.

### Shared SOPP branch math

`compute_sopp_branch_simm16(branch_pc, target)` in `instruction_builder.h` is the single source of truth for the AMDGPU branch encoding `(target - (branch_pc + 4)) / 4`. Used by both the trampoline builder and the DBT code-cave path.

---

## Validators

Three validators sit at the orchestrator boundary, separated so each can evolve independently.

### `is_relocatable_anchor(anchor, anchor_offset, text_bytes, arch, error_out)`

Pure predicate over the anchor instruction and its position. Permanent structural checks only — no `InstrumentationPoint` involvement. Reusable by future predicate-based anchor selection (Instrumentor walks blocks and filters candidates) without inheriting milestone noise.

Rules enforced:

- `anchor_offset` is dword aligned.
- `anchor.size()` is 4, 8 or 12 and fits inside `text_bytes` (subtraction-based bounds check; resists overflow when `anchor_offset` is huge).
- `anchor.raw_encoding()` is non-null.
- `anchor` is not a branch / cond branch / indirect branch / indirect call / program terminator, and `branch_offset_bytes()` is `nullopt`.
- `anchor.reads_pc()` is false: decoded ISA metadata identifies PC readers independently of their target-specific spellings. Set-PC and return-from-exception operations are also excluded by their decoded operation.
- `anchor.amdgpu_operation()` is not `S_CLAUSE`. This predicate sees no surrounding stream, so the orchestrator separately rejects an anchor *inside* a clause run.

`arch` is accepted for target-specific validation without changing the API.

### `validate_anchor(anchor, anchor_offset, text_bytes, pt, arch, error_out)`

Combines `is_relocatable_anchor()` with milestone-scoped policy checks against `pt`: `filter_flags` is zero, `kind` is an admitted instruction or kernel-boundary placement, and neither `probe_args` nor `force_full_exec` is set without a probe. The `probe_obj`/`probe_symbol` pair is consumed (not rejected): consistency (both set or both empty) and symbol resolution happen during point resolution. On success returns a `ResolvedInstrumentationSite` with the captured anchor snapshot (offset, size, original bytes, mnemonic, kind); `probe_index` and `probe_args` are filled later, during point resolution.

### `validate_inline_nop_plan(plan, error_out)`

Defense-in-depth check that the orchestrator-produced `TrampolinePlan` matches the canonical inline-nop shape: exactly one `before_items` entry containing `s_nop 0`, empty `after_items`, `emit_original == true`. Runs only for inline-nop observations at the orchestrator boundary; replacement and probe-call plans use their own validation while the builder stays generic.

---

## Data Types

| Type | Stage | Carries |
| --- | --- | --- |
| `InstrumentationPoint` | request | `anchor_offset`, `kind`, optional `replacement`, `probe_obj`, `probe_symbol`, `probe_args`, `force_full_exec`, reserved `filter_flags` |
| `InstructionReplacement` | replacement payload | owned complete source `expected_bytes` and independently sized `replacement_bytes` |
| `ResolvedInstrumentationSite` | post-validation | `anchor_offset`, `original_size`, `original_bytes`, `mnemonic`, `kind`, `probe_index` (set for probe calls), `probe_args`, `replacement_words`, `replacement_terminates` |
| `ProbeCallable` | probe registry | resolved probe `symbol`, `arch`, `target`, verified `ProbeAbi`, `body_words`, declared `arg_sources` and `force_full_exec`, `output_text_offset` |
| `TrampolinePlan` | builder input | `arch`, `anchor_offset`, `original_size`, `original_words`, `trampoline_offset`, `return_target`, `before_items`, `after_items`, `emit_original`, `patch_anchor`, `returns_to_kernel`, `kernel_sgpr_count`, `entry_storage_base`; probe-call: `is_probe_call`, `probe_after_original`, `probe_target_offset`, `link_pair_base`, `arg_vgpr_base`, `probe_args`, `force_full_exec`, `target_pair_base`, `scc_temp`, `preserve_scc`, `preserve_exec`, `preserve_vcc`, `preserve_m0`, `special_state_saves`, `vgpr_spills`, `sgpr_spills`, `acc_spills`, `spill_bridge_vgpr`, `planned_envelope_word_count`, `builder_clobbers` |
| `TrampolineBytes` | builder output | `patched_anchor_bytes`, `trampoline_words`, `original_byte_offset`, `call_envelope_byte_offset`, `call_envelope_byte_size` |
| `InstrumentationPatch` | per-site summary (test/debug) | `anchor_offset`, `original_size`, `trampoline_offset`, optional `return_target`, `original_bytes`, `patched_anchor_bytes`; probe-call: `is_probe_call`, `probe_symbol`, `probe_target_offset`, `link_pair_base`, `target_pair_base` |
| `InstrumentedSite` | production attribution | `kind`, `original_offset`, `original_size`, effective guest and instrumentation ranges; replacement guest names its body, with size zero for deletion |
| `InstrumentedCodeObject` | `patch()` output | `elf_bytes`, `errors`, optional typed `edit_error`, `warnings`, `sites`, `resources` |
| `InstrumentedCodeObjectDebug` | `patch_with_debug_summaries()` output | `InstrumentedCodeObject` + `patches` |

The debug `return_target` records the emitted plan's return branch destination.
It names the untouched original entry for `KernelEntry`, the continuation after
an ordinary relocated anchor, and is absent for `KernelExit`. Offset zero is a
valid destination, distinct from an absent branch.

The intermediate site/plan types are expected to thicken as the framework grows (e.g. `ResolvedInstrumentationSite` likely gains an ordered list of bodies once multi-point coalescing lands; a layout/negotiation stage will appear between planning and splicing).

---

## Supporting Modules

### Code Object Patcher (`code/patch/code_object_patcher.h`) [shared with DBT]

Owns ELF-level mutations. All operations apply checked branch splices to private original text. The common path applies
its validated original-text anchor edits to a local text buffer, then
assembles the new `.text` (the already-edited original text, the `s_endpgm`
that ends it, then the probe bodies, the `s_nop`-padded entry-prologue stub if
there is one, every trampoline appended after them with `append_words()` /
`append_nop_padding()`, and the code-end padding from `append_code_end_padding()`),
and applies it with a single `replace_text()`. A patch
carrying an entry prologue first calls `redirect_kernel_entry()` to point the
descriptor at the stub, at the descriptor's original file offset, before
`replace_text()` shifts the entry field with everything else. The redirect also
takes the end of the code and lowers a moved entry's `INST_PREF_SIZE` (see
[Launch prefetch](#launch-prefetch)); DBT's descriptor commit passes the end of
its translated `.text` and gets the same rule. After text
replacement, it adds the `.rocjitsu.kernarg` record when entry storage is used.

Resource edits use the descriptor rediscovered in that rewritten image.
`patch_kernel_resources()` validates and updates the requested kernarg,
private-segment, and register metadata together with the descriptor. A spill
grows the private-segment size to `SpillManager::total_private_bytes()` through
this operation, including on the default spill path. Missing metadata or an
insufficient integer encoding rejects the patch before any ELF or site map is
published.

The patcher accepts any well-formed mutation request; layout decisions stay in
the orchestrator. Trampolines live inside `.text` as a local code cave (the same
layout DBT uses) rather than a separate section, so cave offsets are plain
`.text`-relative bytes in `[text_size + 4, text_size + 4 + cave_bytes)`, after
the `s_endpgm` guard at `text_size`.

#### ELF layout assumptions

Rewriting `.text` relies on a fixed set of layout assumptions.
`RewritableCodeObject::verify()` checks them once, on the original object.
Every tool that rewrites `.text` (DBI `patch()` and `patch_entries()`, checked
edits, fault injection, ConSan and DBT) refuses an object that breaks one before
any analysis, and `CodeObjectPatcher` plans or replaces `.text` only when it was
built from a verified object. `ElfAssumption` in `code_object_patcher.h` names
each assumption and the code that relies on it:

- **Contains code.** An allocated executable section holds bytes, or a
  symbol defines a kernel descriptor ROCr loads: a non-local `STT_OBJECT`
  named `<kernel>.kd`, or any defined `STT_AMDGPU_HSA_KERNEL` symbol, whatever
  its name or binding. ROCr starts a kernel wherever a descriptor's entry
  points, whatever the section flags, so an object with a descriptor and no
  executable bytes in `.text` is refused, not passed through. An
  object with neither, such as a module of device globals, has nothing to
  rewrite; `verify()` checks nothing else, and each tool decides what to do:
  DBT passes a same-target one through unchanged with a `data-only` warning,
  and DBI, checked edits, fault injection and ConSan refuse it with a
  `NothingToRewrite` error.
- **One executable `.text`.** Exactly one section is named `.text`, it holds
  bytes, exactly one allocated section is executable, and they are the same
  section. Growth moves
  every other allocated section above `.text` as data, so a branch into a second
  executable section would not follow it. DBT translates, and checked edits
  decode, `.text` only.
- **Well-formed tables.** Header, relocation and symbol tables lie in the image.
  The passes named below read these tables directly.
- **Relocations ROCr accepts.** Each `SHT_RELA` section either has `sh_info`
  zero or names a valid target section, and no target-less `SHT_RELA` record is
  `R_AMDGPU_NONE`; ROCr refuses to load an object that breaks either. `SHT_REL`
  sections are not checked; ROCr does not apply them. The search for relocations
  into `.text` that checked edits use skips a section it cannot sort by target.
- **Loader writes in data.** Every record of a target-less `RELA` section writes
  all of its bytes inside one allocated, non-executable section. The passes that
  remap code pointers and collect edit references find these records through
  sections.
- **No pointer at the old `.text` end.** No `R_AMDGPU_RELATIVE64` addend, and no
  symbol value plus addend of a loader relocation, is the old `.text` end or
  lies between it and the first byte that moves. The growth plan cannot tell
  whether a pointer at the old end names the end of `.text` or the storage after
  it, and grown `.text` takes over the addresses in between.
- **Moved LOADs follow `.text`.** Every nonempty LOAD at or above the old
  `.text` end stores its bytes after `.text` in the file, so growth moves it.
- **No absolute symbols.** No target-less record of an `R_AMDGPU_ABS*` type,
  whose value ROCr computes from its symbol, names an `SHN_ABS` symbol. Growth
  moves a symbol only with its section, and an absolute symbol has none, so ROCr
  would still compute its old address.
- **Scannable kernel descriptors.** Every object (`STT_OBJECT`) ROCr loads as a
  kernel descriptor (named `*.kd`, any size, any binding but local) is a global
  or weak 64-byte descriptor named `<kernel>.kd`, wholly inside the file bytes
  of the section it names (not a zero-fill section), outside `.text` by file
  offset and address, whose entry lies in `.text`. The descriptor scan does not
  read a descriptor that breaks this, and a rewrite of `.text` would overwrite
  one stored there. Holding this does not mean every tool reads the kernel:
  DBT's descriptor translator currently reads global descriptors only, and a
  `.kd` of type `STT_AMDGPU_HSA_KERNEL`, which ROCr also loads, is not checked.
- **Repairable descriptors.** Every `*.kd` symbol in moved storage is a 64-byte
  global object, so the patcher recognizes the descriptor and repairs its entry
  offset.
- **Linked shared object.** The code object is `ET_DYN`, which the AMDHSA ABI
  requires for loading (LLVM `AMDGPUUsage`, `e_type`). In a relocatable object
  the linker still writes descriptor entries and PC-relative literals from
  relocation records the rewrite does not update.

These assumptions narrow what rocjitsu rewrites. Some hand-built layouts that
earlier versions accepted are refused, such as a second executable section below
`.text`, a loader write no section covers, a LOAD above `.text` whose bytes
come first in the file, or a relocatable (`ET_REL`) object.

The checks do not detect every `R_AMDGPU_ABS*` record whose symbol and S + A lie
on different sides of the moved storage. ROCr then computes the symbol's value,
moved or not, plus the old addend, which does not follow the target.

#### Text growth safety

Before any byte moves, `CodeObjectPatcher::plan_text_growth()` decides what
growth moves, and `replace_text()` executes that plan. Allocated sections and
LOADs that start at or above the old `.text` end move by one padded delta.
Addresses outside `.text` (RELATIVE64 addends, translated PC-relative targets,
relocation write addresses) move by range, not by owning section:

- below the old `.text` end, an address stays;
- at the old end, above it and below the first moved byte, or past the end of
  the last LOAD, it is refused;
- otherwise it moves by the delta.

A write address names one byte, so the first byte of moved storage moves even
when it is also the old `.text` end, and the end of the last LOAD is refused.
A pointer may be one past an end, so the end of the last LOAD is accepted and
the old `.text` end is refused.

For `ET_DYN` images, relocation write addresses are addresses only in
target-less relocation sections and in sections that target loaded storage;
offsets into non-allocated metadata are section-relative and stay. Wherever a
write address is an address, a RELATIVE64 addend at or above the old `.text` end
follows the same rule. An `R_AMDGPU_NONE` record outside a target-less
`RELA` section is never applied, so its write address moves when the plan can
move it and otherwise stays; it never refuses growth. When the caller supplies a
code offset map, RELATIVE64 addends into `.text` and symbols defined in `.text`
are remapped through it. Those passes find records through sections, which
reaches every loader write because each lies in a data section.

The checked anchor batch validates edits against the original image. Appending
code can create new relocation-write or mapping overlaps, so `replace_text()`
also validates the loader-visible effects of text growth:

- Before inserting file bytes, every `PT_LOAD` whose file range would grow,
  including a range ending at the insertion point, must map that point to the
  end of the original `.text`. Extending a mapping at another virtual address
  would expose the inserted bytes there as well.
- After the plan moves relocation write addresses, supported ROCr dynamic
  writes must clear the complete final `.text` range. A write address below
  the original text end stays and must not reach into the appended code; a
  write address the plan refuses, such as one between the old text end and the
  first moved byte, rejects the patch before any byte moves.
- After segment layout, images with `PT_LOAD` segments require matching file
  backing for the complete appended range. Every overlap with a LOAD memory
  range must also load the same file bytes as `.text`. Missing backing,
  different file backing, or overlap with zero-fill storage rejects the patch.
- Every originally loaded part of another allocated section must retain its
  backing after layout. A moved section or descriptor symbol must still name
  the corresponding file bytes or zero-fill range in its LOAD; moving section
  metadata without moving its backing rejects the patch.
- For linked ROCr images, every final LOAD memory extent must fit the combined
  allocation calculated from the first LOAD's base and the last LOAD's end.
  This includes alignment padding outside `.text`, not just appended instructions.

The final mapping check also covers segments that neither grow nor move. A
LOAD at or above the old `.text` end whose bytes come before `.text` in the file
would stay in place while appended code and moved storage take over its
addresses; for example, a loader copy from such a segment at the old text end
would overwrite the appended trampoline. Admission refuses that layout (moved
LOADs follow `.text`), so it never reaches the final check.

The final overlap check permits touching memory ranges, empty memory mappings,
and overlaps with matching file backing. Segments moved clear of the appended
text remain eligible. A failed growth check returns through the existing patcher
error path; Instrumentor publishes neither ELF bytes nor successful site records.
Section-only images without LOAD segments retain their offline mutation path.

### Checked edits (`code/patch/checked_text_edits.h`)

This internal backend serves both Instrumentor operations. Source admission and
reference collection are separate from per-batch validation and writing. The
collector checks full-text boundary coverage, ELF/section aliases, relocation
admission, symbol endpoints, raw relative destinations and descriptor entries.
Observation can supply its already decoded pristine index, existing patcher and
resolved descriptor entries. Replacement/query/fork share pristine facts for
independent mutants; both operations use local transactions. Both observation replay and the shared splice accept complete 4/8/12-byte extents.

Replacement/query/fork are the consumers of reusable ownership. A private
`SourceTextFacts` owns the full-text index and collected references behind
`shared_ptr<const ...>`; it does not own the source ELF. Instrumentor performs a
standalone full-section decode when no existing index is available, using the
same decoder-selection policy as observation. For symbol-bounded RDNA4 alignment,
it instead reuses the original CFG so fallthrough and returning calls into a gap
retain the shared rejection rules. Descriptor entries and known branch destinations
into those gaps also reject admission. Gap classification belongs to `.text`,
the only executable section. A fork shares only the resulting immutable
structural facts. Each Instrumentor creates its own
decoder. Source admission checks complete 4/8/12-byte extents and incoming references;
final branch splices preserve those
extents while effective guest bodies can have different lengths. The transaction borrows those inputs for a synchronous call
and writes only after the entire batch passes. It has no factory, cache or PImpl.

Without an explicit relocation map, ELF emission grows only the final function
range, including aliases at that start, to cover the cave. Earlier ranges keep
their original extents so inter-function alignment remains outside function
bodies in both private analysis and emitted objects. Cave code reached from an
earlier function is discontiguous and cannot fit its single ELF symbol range.

The orchestrator passes its existing patcher's text or its local assembly buffer;
it does not emit an intermediate ELF merely to recover text. Diagnostics live
in `text_edit_error.h`, separately from the private writer. Instruction replacement
is requested through Instrumentor, not a second public context/apply API. Kernel
ownership, recipe qualification/selection, dynamic descriptor-write admission and
whole-kernel loaded-mapping ownership and alias qualification stay with the
consumer. Generic structural admission also supports section-only transformations
without a load mapping.

Source admission checks the complete write interval of supported ROCr dynamic
relocations against the original `.text`. A write can start before the section
and still overwrite its first instruction. Overflowing write ends reject; an
interval ending exactly at the section's start does not overlap it. Existing
static, inert and unsupported-form policies remain separate.

The batch also checks aliases of edited bytes in `PT_LOAD` file ranges. Every
mapping of those shared file bytes must expose them at the same virtual address;
otherwise, editing an anchor would also modify bytes visible at another address.

At each edited virtual address, every LOAD file copy must also read the anchor's
own file bytes. A disjoint file range containing another copy of the original
instruction could otherwise restore that instruction over the patched branch.
Empty file ranges perform no copy: modern ROCr zeroes the shared allocation
once, rather than zeroing each segment's tail after copying it.

Aliases outside the edited anchors do not participate in these source checks.
The separate [text growth checks](#text-growth-safety) validate appended code,
moved storage, and the final loader layout. Descriptor ownership and whole-kernel
mapping qualification remain consumer responsibilities.

The reference checks cover decoded direct-branch destinations, text-symbol
start/end offsets, raw RELATIVE64 addend destinations whatever symbol the record
names (ROCr writes load bias plus addend) under the existing allocation policy,
and the kernel entries already collected by observation
resolution. A destination strictly inside an edited instruction is rejected,
including a direct reference from unreachable code. Exact start/end boundaries
remain permitted by this check. Direct branches are resolved with checked
arithmetic in source virtual-address coordinates before comparison with text
offsets. A valid backward branch to an address below `.text` is not an address
underflow; genuinely unrepresentable addresses are rejected. Symbol values are
normalized by the text address. Relocation
admission and symbol remapping inspect complete records before a partial tail;
unrelated and nonallocated references retain the existing patcher policy.

These checks do not resolve addresses computed by instruction sequences, such
as `s_getpc_b64` followed by arithmetic and a load or `s_setpc_b64`. They do not
prove that no other instruction can access the edited bytes. A nonempty anchor
batch rejects known `s_cbranch_cdbg*`, `s_subvector_loop_begin`, and
`s_subvector_loop_end` forms lacking destination metadata rather than treating
their missing metadata as an absent reference; adding full branch metadata or
computed-address analysis is separate work.

### Instruction Builder (`code/builders/instruction_builder.h`) [shared with DBT]

ISA-parameterized helpers for encoding common instructions (`s_branch`, `s_nop`, `s_mov_b32`/`s_mov_b64`, `s_cselect_b32`, `s_getpc_b64`, `s_swappc_b64`, etc.) and the SOPP branch math (`compute_sopp_branch_simm16`). Used by both the trampoline builder and the DBT code-cave path. SOPP format is identical across AMDGPU generations but opcodes differ; always go through these helpers, never hardcode opcodes. (Moved from `code/patch/` to `code/builders/` alongside `spill_builders.h`.)

### Spill Builders (`code/builders/spill_builders.h`) [DBI-only]

Multi-word, generation-specific encoders for the spill bracket, split out from the scalar helpers because their prefixes/opcodes move by ISA and they return variable-length word lists. Not shared with DBT (which emits scratch through its own target-specific path):

- `build_scratch_store_dword` / `build_scratch_load_dword` — per-lane scratch store/load. CDNA3/CDNA4 use the gfx9 FLAT `seg=SCRATCH` encoding (2 words, 13-bit signed offset, `lds`=0); RDNA4 uses the dedicated VSCRATCH encoding (3 words, 24-bit offset, `sve`=0). Both take an `acc` flag that, on CDNA, sets the FLAT `acc` bit to address the AccVGPR file directly (RDNA returns failure — no acc file).
- `build_v_writelane_b32` / `build_v_readlane_b32` — the SGPR↔VGPR lane bridge (VOP3; CDNA prefix `0x34`, RDNA `0x35`).
- `build_wait_loads_complete` / `build_wait_stores_complete` — the async-access fences. CDNA uses a unified `s_waitcnt`; RDNA4 splits into `s_wait_loadcnt` (loads on LOADCNT) and `s_wait_storecnt` (stores on STORECNT). `build_wait_all_loads_complete` is the boundary drain used by `emit_probe_call`.

These builders return `FailureOr` for unsupported architectures or register files and emit diagnostics through an optional `DiagnosticEmitter`. `emit_probe_call` propagates failure as `std::nullopt` with spill-bracket or boundary-drain context in `error_out`. The hard arch gates on spilling are these builders, `max_scratch_offset_bytes`, and — in the orchestrator — `arch_has_accvgpr` (AccVGPR spills require an AGPR file) and `arch_has_unified_vgpr_allocation` (which selects the descriptor's ACCUM_OFFSET split used to size the AccVGPR window).

### Vector Builders (`code/builders/vector_builders.h`) [DBI-only]

The plain VALU ops emitted outside the spill bracket, which `instruction_builder.h` (scalar by construction) and `spill_builders.h` (scoped to the bracket) are not the home for. Today the two argument-materialization forms of `v_mov_b32`: `build_v_mov_b32_imm`, the `v_mov_b32 vN, <literal>` pair — a VOP1 word whose `src0` names the literal constant, plus the literal word — and `build_v_mov_b32_src`, the single-word `v_mov_b32 vN, <src>` used for a register-sourced argument slot (the EXEC temp holding the anchor mask). Both return `FailureOr` with an optional `DiagnosticEmitter` for unsupported architectures or literal sources. `build_v_mov_b32_src` rejects the 32-bit literal `src0` code, since that form needs the trailing literal word only `build_v_mov_b32_imm` emits. It also rejects CDNA5 selector 254 (`OPR_SRC_SRC_LITERAL64`), which requires two trailing literal words. Both cover all ten AMDGPU targets, each through its own generation's builder and opcode table — the encodings agree at this opcode, but the generated VOP1 `op` field is 7 bits on cdna5 and rdna4 and 8 bits on the other eight generations, so a shared packer would be right only for opcodes that fit both.

### Scalar Memory Builders (`code/builders/smem_builders.h`) [DBI-only]

SMEM is scalar but not SOP, so `instruction_builder.h` (SOP-only by its own documentation) is not its home, and it is not part of the spill bracket `spill_builders.h` covers. Today `build_s_load_dwordx2` and `build_wait_scalar_loads_complete`, both covering **all ten AMDGPU targets**. These are pure encoders with no DBI-specific semantics, so they follow `instruction_builder.h` and `vector_builders.h` rather than `spill_builders.h`, whose narrower scope comes from the scratch addressing modes and the CDNA `acc` bit.

The wrapper exists because three things vary and every one of them is silent when wrong.

**SBASE is the register index halved** on every generation, and the decoder multiplies it back, so an unhalved base loads through the wrong address.

**"No SGPR offset" has two shapes.** CDNA1–4 gate the register and the immediate with independent `SOFFSET_EN` and `IMM` bits, so an immediate-only load clears the former and sets the latter. RDNA has neither bit and instead carries an always-present `SOFFSET` field that must name NULL. **The NULL code moved**, from 125 on RDNA1/2 to 124 from RDNA3 on. Leaving it zero names `s0`, so the load silently adds whatever that register holds. Each case takes the code from its own generation's operand table for that reason.

**The immediate field changes name and width**: `offset` at 21 bits through RDNA3.5, `ioffset` at 24 bits on RDNA4 and CDNA5. Both are **signed**, so `max_smem_byte_offset` bounds a forward offset one bit below the field width (`0x0FFFFF` and `0x7FFFFF`) rather than at the unsigned maximum.

The scalar-load wait is a separate counter from anything in `spill_builders.h`: the monolithic `s_waitcnt 0` covers it through RDNA3.5, but GFX12 splits the counters and it becomes `s_wait_kmcnt` (CDNA5 has no `s_waitcnt` opcode at all). `build_wait_loads_complete`'s LOADCNT orders VMEM, not SMEM.

**Two things no simulator test can validate**, both instances of the standing rule that the simulator does not model everything hardware does. The model builds RDNA's offset operand from the immediate alone and ignores `SOFFSET` entirely. And it retires scalar loads synchronously, so removing the completion wait does not change a simulated result.

The *decoded operand* zero-extends the immediate (`generated/cdna3/smem.cpp`), but the executed address does not: `addr_calc_scalar.h` sign-extends with `(offset << 11) >> 11`, RDNA4/CDNA5 with `(ioffset << 8) >> 8`. An out-of-range offset runs backwards in simulation too, so it is observable. The builder's bound rejects it first.

`tests/patch/smem_builder_test.cpp` asserts SOFFSET against the *encoded word*, since a decode discards it. The offset bound is covered differently: the builder rejects an out-of-range offset, so the test asserts the rejection rather than inspecting a word. The wait has no in-tree observable and is documented rather than tested.

### Kernel Descriptor Scan (`code/kernel_descriptor_scan.h`) [shared with DBT]

Enumerates a code object's kernel descriptors and derives per-kernel allocation facts. `scan_kernel_descriptors(image, text_offset, text_size)` returns each kernel's descriptor file offset, entry, and `private_segment_fixed_size`, with overflow-safe extent checks and a descriptor-bounded-by-owning-section guard (rejects malformed ELFs). `kCdnaSpecialSgprTailReserve` is the number of SGPRs at the top of a CDNA allocation that can hold special registers; `ordinary_sgpr_bound` excludes them, and both the entry-storage planner and the probe-call envelope temps stay below it. `kernel_wavefront_size` and `descriptor_vgpr_granularity_for_wavefront` decode the wave-size-dependent VGPR encoding granule (shared with DBT so the two cannot diverge); the orchestrator multiplies `(GRANULATED_WORKITEM_VGPR_COUNT + 1)` by that granule to get the kernel's VGPR count. The orchestrator rejects multi-kernel objects only on the paths needing one kernel's allocation (argument passing, spilling, and the entry prologue) and, for any probe call, when the kernels mix Wave32 and Wave64. `min_kernel_sgpr_count` reduces over every kernel.

The same header decodes the descriptor's kernarg fields, also shared with DBT. `kernarg_segment_ptr_slot` returns the user-SGPR index the kernarg pointer occupies, which is the summed width of whichever of private_segment_buffer (4), dispatch_ptr (2) and queue_ptr (2) the descriptor enables ahead of it. It answers whether or not the pointer is enabled, so a caller *inserting* the pointer can ask for the slot before setting the bit. `kernarg_segment_ptr_sgpr` is the narrower question, empty unless `has_kernarg_segment_ptr`. `kernarg_preload_length` / `kernarg_preload_offset` decode the two halves of the one `kernarg_preload` field. `kernel_descriptor_initial_sgpr_count` returns one past the last SGPR initialized at launch. RDNA4 and CDNA5 supply workgroup IDs in TTMPs, so an enabled WORKGROUP_INFO occupies the first SGPR after the user block. On other targets the enabled workgroup-ID SGPRs come first, followed by WORKGROUP_INFO. Targets with a private-segment wave-offset SGPR append it last. DBT repairs this range when inserting a kernarg pointer, and DBI uses it as a floor for framework storage.

The pointer those first two name is **live only at the kernel entry**. Nothing reserves the pair; the register allocator reclaims it after its last use, which in compiled kernels is typically within the first handful of instructions. A consumer that needs the value at an arbitrary later site has to capture it at entry rather than read the pair there.

### Register Liveness Analysis [shared with DBT]

**Files:** `code/analysis/liveness.h`, `code/analysis/liveness.cpp`, `code/analysis/def_use_chain.h`, `code/analysis/def_use_chain.cpp`
**Used by:** DBT semantic translator; the DBI probe-call register planner (liveness at the anchor feeds dead-register selection for the link/target pairs and SCC temp, and the spill-set computation)

Kernel-scoped backward register liveness over the CFG embedded in `BasicBlock`. Callers construct a `LivenessAnalysis` from one `KernelBlockScope` (the blocks reachable from one kernel descriptor entry). Successor/predecessor edges that leave the scope are ignored, so one decoded code object containing N kernels yields N independent analyses.

#### What it tracks

Ordinary SGPRs, VGPRs, and AccVGPRs via `RegisterSet`. `InstDefUse` records explicit operand defs and uses plus instruction-level implicit hooks; the only implicit hook today is the FLAT `saddr` SGPR-pair use that does not appear as an explicit operand.

A wave-mask SGPR operand (a compare or carry-out result, a conditional-move selector, a carry-in) is one SGPR in Wave32 and a pair in Wave64, but RDNA decoders name the pair; the decoder marks it with `Operand::is_wave_mask()`, generated from the ISA's `FMT_NUM_M64` data format. `InstDefUse` and `LivenessAnalysis` therefore take the wave size the code executes at as a required argument and narrow these operands to the low SGPR at 32. Left as a pair, a Wave32 `v_cmp_*_e64 s0` would kill `s1`, and `plan_probe_call` could take a live `s1` as a temp. DBT passes the guest kernel's wave size. DBI runs one analysis over every decoded block, so the instrumentor passes the wave size its kernels share and refuses a probe call in a code object whose kernels mix Wave32 and Wave64. The probe-body analyses use the same wave size: probe live-in (`probe_live_in`) refuses a Wave32 probe that reads the SGPR above its own compare's destination, and probe clobbers (`probe_clobber`) leave that SGPR out, so the call does not spill it.

#### What it does NOT track

- EXEC, VCC, SCC, M0, FLAT_SCRATCH, TTMP — special architectural state. The `RegClass` enum names these, but they are excluded from the backward-liveness dataflow by the ordinary-register projection of `RegisterSet`. See the special-state note below for how they are still preserved, and for what a probe that *reads* them gets.
- Cross-kernel CFG. Edges that leave the kernel scope are silently dropped.
- Memory dependencies. Liveness is purely register-based.

<a id="special-state-preservation"></a>

#### Special state (EXEC / VCC / SCC / M0)

EXEC, VCC, and M0 accesses exposed by the decoder as special-state operands populate a probe's `ProbeClobberSummary.touches_{exec,vcc,m0}` flags. The summary scans source and destination operands, so these flags include reads as well as writes (e.g. `v_cmp` → VCC, `v_cmpx` → EXEC). These registers are **not** part of backward liveness, which uses the ordinary-register projection of `RegisterSet`. The orchestrator preserves EXEC and VCC **unconditionally** because implicit-def detection is not proven comprehensive (a truly operand-less implicit def could be missed); M0 preservation follows `touches_m0`. Preservation therefore does not depend on liveness, and EXEC/VCC preservation does not depend on the probe's clobber summary. This is why the trampoline can reserve EXEC/VCC/M0 temps even though liveness never reports them.

The same ordinary-register projection bounds the probe live-in gate in the other direction: special-state reads do not enter its reported live-in set. A probe that reads only special state before writing it is accepted with an empty live-in set and runs against whatever the envelope leaves in that register. This is a deliberate boundary — special state is the trampoline's to preserve, and the live-in gate covers ordinary registers only (`code/patch/probe_live_in.h`) — but it is worth knowing per register what "whatever the envelope leaves" means:

- **SCC** — the probe never sees the anchor's SCC. The envelope's SCC save/restore (`s_cselect_b32` / `s_cmp_lg_u32`, see [Instrumentation Flow (probe-call)](#instrumentation-flow-probe-call)) brackets the whole sequence and so protects the **host kernel's** SCC across instrumentation; it does not deliver it to the probe. The `s_getpc_b64` + 64-bit add chain that materializes the call target runs *after* the save and writes SCC, so the probe is entered with that carry-out. A probe branching on SCC before writing it therefore branches on envelope arithmetic, deterministically wrong rather than merely stale.
- **M0** — carries the anchor's value. On GFX9/CDNA a `ds_*` instruction implicitly reads M0, which a kernel prologue initializes, so an LDS-using probe works only while no instruction upstream of the anchor rewrote M0 (`s_movrel*`, GWS, `s_sendmsg`, a strided DS op). Nothing verifies that.
- **EXEC / VCC** — carry the anchor's value; the envelope restores the anchor mask before the call precisely so the probe runs under it. EXEC is forced to `-1` around the spill store/load, and across the call only when the probe declares `force_full_exec`.

Covering these reads in the live-in gate needs a special-state analysis beyond the current ordinary-register liveness.

### Probe Live-Ins

**Files:** `code/patch/probe_live_in.h`, `code/patch/probe_live_in.cpp`

The complement of `probe_clobber`: what does the probe body *read* before defining it? `analyze_probe_live_ins()` builds the probe object's CFG (probe entry passed as an `extra_split_point`), forms the block scope with `reachable_kernel_blocks()`, runs `LivenessAnalysis` over it, and returns the entry block's live-in set minus `supplied_registers(abi)`. That subtraction is the `s[30:31]` return link plus the argument VGPRs the ABI's declared count covers.

A non-empty result is a probe expecting state that only exists at kernel entry — `workitem_id_x` in `v31`, written by the kernel's own prologue — which a trampoline at an arbitrary anchor cannot reproduce. `Instrumentor::resolve_points()` rejects the site. This is also how a declared argument count is verified against the body the compiler actually emitted; see [Probe arguments](#probe-arguments).

CFG liveness rather than a linear scan of the body words: a def under a forward branch does not reach a use after the join, so a linear walk would report a smaller footprint than the body has.

The analysis sets `LivenessAnalysisOptions::exec_masked_defs_kill`, so a masked vector write counts as writing the whole register. Without it no masked def is ever a kill and every VGPR the probe reads — including ones it defines itself — is reported as an input. The probe owns its own EXEC; the option's doc states what that obliges.

Callable probes enter with VSKIP proven clear. Dispatch establishes that state
for KernelEntry probes; other sites require a proof on the effective guest CFG.
When no decoded instruction may enable VSKIP, resolved local calls also preserve
this state if their return links remain intact. The bounded proof follows scalar
copies and constant-lane saves/restores of the incoming return pair, including
non-leaf callees; unknown transfers, damaged links, and recursive summaries
remain unproven. On CDNA1–4, clear GPR indexing can use the same bounded flow
proof with an independent check for GPR-indexing enables. These establish MODE
preconditions; EXEC and interprocedural register liveness retain their own checks.
Probe bodies that may enable VSKIP are rejected because the call envelope also
requires vector instructions to execute. Probe live-in analysis seeds its entry
with this callable precondition, independently of its EXEC policy.
`validate_points()` checks per-site MODE and storage state alongside structural
and probe-body contracts. Patch preflight additionally checks physical register
usage, allocation and spill requirements.

Fail-closed, each with a distinct message: an unrecognized convention; gfx1250/CDNA5 without a proof that all `MODE.VGPR_MSB` roles are zero at each call site (analysis starts at the sole kernel entry and can follow one validated direct call to a local helper that preserves the VGPR bank state); relative (`v_movrel*`) or GPR-indexed (`MODE.GPR_IDX_EN`) VGPR access, which displaces an encoded index at runtime and so loses live-ins rather than inventing them; relative SGPR access (the `s_movrel*` family, which displaces its index through M0 the same way), rejected by a mnemonic scan rather than by liveness, which models no scalar equivalent; a probe object without exactly one `.text`, or a body outside it, since `BasicBlock::build()` decodes nothing else and restarts its offsets per section; a body ahead of its section; no decoder for the arch; an undecodable `.text`; and an entry offset that starts no decoded block.

### SpillManager

**Files:** `code/patch/spill_manager.h`, `code/patch/spill_manager.cpp`

Per-kernel scratch-layout planner for DBI spill/fill slots. Probe-call trampolines use it to reserve byte offsets within per-lane scratch where saved SGPRs / VGPRs / AccVGPRs go before a probe runs and from which they are restored after; the orchestrator writes the bumped `total_private_bytes()` back into the descriptor (see [Code Object Patcher](#code-object-patcher-codepatchcode_object_patcherh-shared-with-dbt)). Not consumed by the inline-nop pipeline. Slots are laid out above the kernel's existing scratch via the shared `PrivateSegmentCursor` (an aligned, overflow-safe byte-range allocator, defined inline in `spill_manager.h`), so DBI slots can start above DBT's high-water mark when both passes run. Note that a DBT output already carrying a `.rocjitsu.kernarg` extension cannot take a prologue-bearing patch, for the reason given under [the wrapper contract](#the-kernarg-wrapper-contract).

#### Responsibilities

- Reserve a "DBI spill zone" appended above the kernel's existing `private_segment_fixed_size`, aligned to 16 bytes.
- Hand out stable per-register byte offsets within that zone. Registers cannot get more than one offset.
- Enforce a hard per-lane scratch cap. Allocations that would push the bumped total past the cap fail; on failure the manager state is unchanged.
- Compute the bumped `private_segment_fixed_size` that the kernel descriptor patcher will write back.

#### What it is not

- Not a memory allocator. SpillManager only computes layout.
- Not the code generator. SpillManager hands out offsets; emitting the actual `scratch_store` / `scratch_load` (or the writelane/readlane bridge and `acc`-bit variants) is the trampoline builder's job (see [Spill Builders](#spill-builders-codebuildersspill_buildersh-dbi-only)).

#### Public API

```cpp
class SpillManager final {
public:
  static constexpr uint32_t kSlotBytes = 4;         // one 32-bit lane per slot
  static constexpr uint32_t kDbiZoneAlignment = 16; // zone start alignment

  SpillManager(uint32_t original_private_bytes, uint32_t per_lane_scratch_limit);

  std::optional<uint32_t> allocate_slot(RegisterRef reg);
  std::optional<uint32_t> allocate_slots(RegisterRef reg, unsigned width);
  bool                    reserve(const RegisterSet &set);
  uint32_t                total_private_bytes() const;
  std::optional<uint32_t> offset_for(RegisterRef reg) const;
};
```

`allocate_slots` is the common multi-lane case (SGPR pair, 64-bit VGPR pair). `reserve` performs an upfront capacity check across the whole set so a partial allocation can never become visible. `offset_for` is the lookup used by code generators when emitting the matching `scratch_load` after a probe.

### RegisterRef / RegisterSet [shared with DBT]

**File:** `isa/register_set.h`
**Used by:** DBT semantic translator, DBI SpillManager and liveness

ISA-independent register-file model. `RegisterRef` is `(RegClass, uint16_t index, uint8_t width)` measured in 32-bit lanes. `RegisterSet` is three disjoint bitsets (SGPR / VGPR / ACC_VGPR) sized to the union of CDNA and RDNA hardware bounds (`REGISTER_SET_MAX_*`). For scratch selection across both families, `REGISTER_SET_ALLOCATABLE_SGPRS` gives the conservative `min(CDNA, RDNA)` bound.

RegisterSet uses fixed `uint64_t` words on every host. Bulk operations dispatch through `lib/array`. Its [tests](../lib/array/tests/) exercise the scalar backend and each SIMD tier supported by the host.

`RegisterSet` exposes `expand` / `erase` / `contains` / `none` / `size` / `intersects`, the standard set operators (`|=`, `&=`, `-=`), and a `for_each` visitor that yields tracked single-lane `RegisterRef`s in (SGPR, VGPR, AccVGPR) ascending-index order.

---

## Instrumentation Flow (inline-nop)

For a code object with one queued `BeforeInst` at `anchor_offset` and no callable probe:

1. **Lazy block decode:** On the first stage that needs the CFG, check source-target admission and select the concrete-target decoder, or the caller architecture's decoder when no concrete target binding exists. `BasicBlock::build` populates `blocks_`, and decoded instructions populate the full-text `InstructionBoundaries` index. An unsupported architecture or recognized source mismatch surfaces as a fatal error here. The final checked batch uses this same selection.
2. **Validate:** `validate_points()` walks `points_`; for each, `find_instruction_at_offset()` locates the decoded `Instruction`, then `validate_anchor()` runs milestone-scoped + structural checks and produces a `ResolvedInstrumentationSite` capturing the original bytes.
3. **Plan + build (preflight):** For each site, `make_trampoline_plan(site, arch, trampoline_offset)` produces a canonical inline-nop plan (`before_items = {{ s_nop 0 }}`, `emit_original = true`); `validate_inline_nop_plan()` rechecks shape; `TrampolineBuilder::build(plan)` lowers it to `TrampolineBytes`. The trampoline cursor begins one word past `patcher.text_size()`, after the `.text` end guard (the first byte of the local cave), and advances by each built trampoline's size. Nothing is written to the patcher yet.
4. **Assemble + replace:** Once every site preflighted, collect the original-text anchor edits and apply them as one local checked transaction to the private text buffer, borrowing the source, selected decoder, full-text index, patcher, and collected kernel entries. Append the `.text` end guard (`s_endpgm`), probe bodies, the entry stub, and trampolines in their planned order, then the code-end padding. A KernelEntry callback changes the appended stub branch and does not produce an original-text anchor edit. A single `patcher.replace_text()` grows `.text` in place and fixes up the surrounding ELF (section/segment sizes, moved symbols, descriptor entries); Instrumentor retains responsibility for resource metadata.
5. **Emit:** `patcher.emit()` returns the patched ELF.

The trampolines live inside `.text`, immediately after the original kernel bytes (like what DBT currently does). Keeping a single executable `.text` section avoids loaders that only treat `.text` as executable, and keeps cave offsets expressible as `.text`-relative bytes. Because the original bytes do not move, no branch offsets in the original code are relocated — only the in-place `s_branch` at each anchor is rewritten. One site lays out as:

```
.text:
  [original kernel bytes]
  ...
  @ anchor_offset:
    s_branch <trampoline>       <-- forward branch into the local cave
  ...
  @ text_size:
    s_endpgm                    <-- guard: a wave falling off the original code ends here
  [local cave, after the guard]
  @ trampoline_offset:
    s_nop 0                     <-- inline-nop body (the probe-call variant is described below)
    <relocated original word(s)> <-- 4, 8 or 12 bytes, same encoding as the anchor
    s_branch <return>           <-- back to anchor_offset + original_size
  [code-end padding]
```

The cave ends with the padding the compiler ends `.text` with (LLVM's `EmitCodeEnd`, built by `append_code_end_padding()`), because the instruction prefetcher runs ahead of the last instruction it executes. GFX10 and later pad with `s_code_end` to an instruction-cache line (64 bytes on GFX10, 128 from GFX11), then 3 more lines; gfx90a, gfx94x and gfx950 pad with `s_nop 0` to 64 bytes, then 16 more lines; gfx908 has none. A patched object grows by at most 508 bytes more on GFX11+, 252 on GFX10 and 1,084 on CDNA2-4.

Branch offsets are computed in SOPP `simm16` units; the trampoline must lie within `±32768 * 4` bytes of the anchor. For unusually large kernels this would require trampoline islands, which remain future work (same constraint as DBT code caves).

---

## Instrumentation Flow (probe-call)

A probe-call point sets `probe_obj` + `probe_symbol`. Resolution copies the probe's self-contained body (`rj_nop_probe`: `s_waitcnt` then `s_setpc_b64 s[30:31]`) once into the cave; sites sharing a `(probe_obj, probe_symbol)` reuse that one copy. The cave is laid out as `[probe bodies][s_nop padding][entry stub][trampolines][code-end padding]` after the original kernel bytes and the `.text` end guard; the padding and stub are present only when the kernel has an entry prologue. The forward `s_branch` at the anchor targets the trampoline (not the body); the trampoline *calls* the body via `s_swappc_b64`.

The relocated original precedes the call envelope for `AfterInst` and follows
it for `BeforeInst`:

```
.text:
  [original kernel bytes]   @ anchor_offset: s_branch <trampoline>
  ...
  [copied probe body]       @ probe_target_offset:
    s_waitcnt ...
    s_setpc_b64 s[30:31]    <-- returns through the link pair
  [s_nop padding]           <-- only with an entry prologue: to the entry's residue mod 256
  [entry stub]              <-- descriptor enters here: prologue, then s_branch <original entry>
  [trampoline]              @ trampoline_offset:
    <relocated original word(s)>        <-- AfterInst only: before the envelope
    <in-flight-load drain>              <-- s_wait_loadcnt / s_waitcnt; also emitted on no-spill sites
    s_mov_b64    <exec_temp>, exec      <-- EXEC save (preserve_exec || needs_full_mask)
    s_mov_b64    <vcc_temp>,  vcc       <-- VCC save  (preserve_vcc)
    s_mov_b32    <m0_temp>,   m0        <-- M0 save   (preserve_m0)
    s_mov_b64    exec, -1               <-- widen to full mask (spill / argument / full-exec site)
    [spill prologue]                    <-- VGPR/acc direct stores; SGPR writelane + store; store wait
    [register backups]                 <-- explicit register-growth policy
    s_wait_alu 0xfffe                   <-- RDNA4: after scalar saves, before their consumers
    v_mov_b32    v[arg_base + i], <lit> <-- one per immediate probe_args entry, all lanes
    v_mov_b32    v[arg_base + i], <exec_temp{,+1}> <-- one per AnchorExecLo/Hi entry
    v_mov_b32    v[arg_base + i], <entry_storage{,+1}> <-- one per LogBufferPtrLo/Hi entry
    s_mov_b64    exec, <exec_temp>      <-- restore anchor mask (absent under force_full_exec)
    s_cselect_b32 <scc_temp>, 1, 0      <-- SCC save (preserve_scc)
    s_getpc_b64  s[target_pair]
    s_wait_alu 0xfffe                   <-- RDNA4: guard the new PC value
    s_add_u32    s[target_lo], s[target_lo], (probe_target - pc)@lo
    s_addc_u32   s[target_hi], s[target_hi], (probe_target - pc)@hi
    s_wait_alu 0xfffe                   <-- RDNA4: guard both completed address halves
    s_swappc_b64 s[30:31], s[target_pair]   <-- call: PC=body, return->s[30:31]
    <in-flight-load drain>              <-- guards restores/host against the probe's own loads
    s_cmp_lg_u32 <scc_temp>, 0          <-- SCC restore
    s_mov_b64    exec, -1               <-- re-widen to full mask for the loads
    [spill epilogue]                    <-- SGPR load + wait + readlane each; VGPR/acc direct loads; load wait
    [register restores]                <-- explicit register-growth policy
    s_mov_b64    exec, <exec_temp>      <-- EXEC restore
    s_mov_b64    vcc,  <vcc_temp>       <-- VCC restore
    s_mov_b32    m0,   <m0_temp>        <-- M0 restore
    s_nop        <n>                    <-- GFX9 wait-state pad after an SGPR or M0 restore
    s_wait_alu 0xf1fc                   <-- RDNA4: completed restores before guest resume
    <relocated original word(s)>        <-- BeforeInst only: after the envelope
    s_branch <return>                   <-- back to anchor_offset + original_size
  [code-end padding]                    <-- after the last trampoline
```

The diagram labels both placements. With `probe_after_original=true`, the
relocated original executes at the trampoline
start, before the first in-flight-load drain; the envelope's internal order stays
the same, and the return branch still follows it. With `emit_original=false`,
both placements omit the original and start with the envelope. Post placement
requires the caller obligations described under [TrampolineBuilder](#trampolinebuilder).

The diagram describes the builder's conditional emissions; production probe calls request EXEC/VCC preservation as described in [Special state](#special-state-preservation). EXEC saves and restores appear when `preserve_exec || needs_full_mask`; VCC and M0 follow `preserve_vcc` and `preserve_m0`. The remaining lines are conditional: the `v_mov_b32` block is empty when the site passes no arguments; the `[spill prologue]` / `[spill epilogue]` are empty when `spill_set` is empty (leaving the plain SCC-bracketed call). The full-mask window's `exec` toggles appear whenever the site spills, passes arguments, **or** runs the probe under a full mask. A site with nothing to spill still opens the window, and still emits the re-widen over an empty epilogue so the planner and emitter count the same toggles unconditionally. Three toggles by default; two under `force_full_exec`, which drops the pre-call restore. See [TrampolineBuilder → Spill bracket](#spill-bracket) for the bracket contents. The `s_getpc_b64` + 64-bit add chain is `.text`-relative, so the materialized target is load-base-independent; the `±simm16` branch range only constrains the forward/return `s_branch`es, not the call.

The `s_nop` appears only on GFX9 (CDNA1-4), which does not interlock a VALU write of an SGPR against a later vector-memory read or lane select of it, or a SALU write of M0 against a later M0 reader (LLVM `GCNHazardRecognizer::checkVMEMHazards`, `checkRWLaneHazards`, `checkReadM0Hazards`). A restored SGPR needs 5 wait states before a vector-memory read of it (resource, `soffset`, `saddr`), which also covers a `v_readlane`/`v_writelane` lane select (4) and a gfx94x VALU read (2). A restored M0 needs 1 before `s_movrel*`, `s_sendmsg`, GDS, LDS DMA or an LDS-direct read. GFX10+ interlocks these GFX9 wait-state cases. RDNA4 uses `s_wait_alu 0xf1fc` at the envelope boundaries and after restores, before the guest resumes. `emit_probe_call` counts the instructions after the last `v_readlane` (reloads, their wait, the special-state restores) and after the M0 restore (none), and tops up the larger shortfall with one `s_nop`, so a site whose reloads already fill the gap pays nothing. The pad also covers the guest instructions the return branch reaches, which are further away still. It depends on the spill sets, which are filled after planning, so it is accounted next to the bracket rather than in `planned_envelope_word_count`.

RDNA4 additionally requires `sa_sdst(0)` (`s_wait_alu 0xfffe`) between a SALU
write and a later SALU/VALU read when the SGPR pair has previously been read by
VALU (RDNA4 ISA §5.7). Boundary waits do not cover later envelope writes. The
emitter guards the scalar-save batch before argument/mask consumers, the
`s_getpc_b64` result before the adds, and both added address halves before
`s_swappc_b64`. These internal waits are included in
`planned_envelope_word_count`; the boundary and final restore drains remain
accounted separately. The PC-relative
delta uses the instruction immediately after getpc, including its guard, so the
inserted waits preserve the materialized call target. This handling is in the
shared DBI envelope; it does not require an analysis-specific lowering path.

### Mask policy

By default the probe runs under EXEC at the selected observation point: before
the anchor for `BeforeInst`, and after it for `AfterInst`. The envelope saves
that mask at entry and restores `<exec_temp>` before the `s_swappc` to the probe.
With the original omitted, the observed mask is the guest mask at trampoline
entry regardless of the placement flag.

`InstrumentationPoint::force_full_exec` keeps the full-mask window used for
spills and argument writes open across the call, so the probe body runs with
every lane enabled. The observed guest mask is restored afterwards before the
guest resumes.

This permits uniform bookkeeping and probes that consume an explicitly saved guest mask as data. A probe relying on execution under the original mask uses the default; per-lane operands passed under full EXEC must be interpreted using the saved mask.

**Cost is one toggle, not a new mechanism.** A masked site emits three `exec` writes (widen, restore, re-widen); a full-exec site emits two. The re-widen stays: the probe itself may narrow `EXEC` while it runs, and the spill epilogue has to reload under a full mask regardless.

**The policy is a property of the probe, not of the site**, so it is recorded on the `ProbeCallable` alongside the argument shape and is *not* part of `ProbeKey`: two points naming one probe with different mask policies are not two probes, and the second declaration is rejected rather than resolving a byte-identical second body. Nothing verifies the claim that a probe is uniform: the caller declares it, the same way it declares the argument count. What keeps that from being dangerous is gate 5: a probe with implicit live-ins is rejected outright, so a full-exec probe can only read the arguments the trampoline handed it, and those were written under `EXEC = -1` and are therefore defined in every lane.

**The guest's mask can be passed as a value.** `ProbeArgSource::AnchorExecLo` / `AnchorExecHi` name argument slots the framework fills from the saved anchor `EXEC` pair rather than from a build-time constant, so a uniform probe can still report which lanes were active. The value is read from `<exec_temp>`, not from `exec`: the argument writes run inside the full-mask window, where the live register no longer holds the guest's mask. Passing one therefore requires the site to have saved `EXEC`, which `plan_probe_call` reserves for. `AnchorExecHi` is rejected on a Wave32 kernel, whose `EXEC` is a single dword.

### Probe arguments

A point may carry `probe_args`, a list of 32-bit values handed to the probe, each naming where the framework sources it (`ProbeArgSource`: a build-time constant, one of the two dwords of the anchor `EXEC` mask, or one of the two dwords of the framework's entry storage). They arrive in consecutive VGPRs from `ProbeAbi::arg_vgpr_base` (`v0` today), one dword per register, in order — the AMDGPU function calling convention's placement for explicit scalar arguments.

**The count is declared, not inferred.** Nothing in a compiled body distinguishes "reads `v0` as its first argument" from "reads `v0` uninitialized", so the caller states how many dwords it is passing and `derive_probe_abi(cc, num_arg_dwords)` builds the ABI from the pair. `is_valid_probe_abi()` re-derives from an ABI's own count and compares, so a hand-built ABI whose argument window its convention would not choose is rejected.

**Verification is the live-in analysis, unchanged.** `supplied_registers()` widens to cover the argument VGPRs, and the existing "residual live-in set must be empty" rule then does the work: a declared argument the body reads subtracts away; one it reads but the caller did not declare survives and fails the site by name. Acceptance is "nothing left over" rather than "reads exactly what was declared", so a probe that ignores an argument it was handed is not rejected — wasteful, not unsafe. There is no argument-specific code in the analysis.

**The framework's entry storage can be passed as a value.** `ProbeArgSource::LogBufferPtrLo` / `LogBufferPtrHi` name argument slots filled from `TrampolinePlan::entry_storage_base`, the persistent SGPR pair the kernel-entry prologue loaded the DBI payload pointer into. Unlike the `EXEC` sources, these read a pair that is live across the whole kernel rather than one the envelope just saved, so `plan_probe_call` keeps every dead-register choice off it at every site of such a kernel, not only the ones passing the pointer on. Liveness cannot supply that exclusion: the prologue's write lives in the cave, so the pair reads dead at every anchor. Three things fail the site closed: a plan naming no pair, a pair outside the kernel's ordinary SGPRs, and a probe body that writes the pair (nothing saves and restores it, so the value would be gone for every later site). `s_movrel*` anywhere in the kernel fails the entry prologue closed, since the storage floor is an operand scan that an M0-displaced write can land above. The prologue is not idempotent, so it runs from a stub only dispatch reaches (see *Placement*). `Instrumentor::patch()` requires an explicit `CallerSuppliedWrapper` binding for entry-storage arguments; resource changes also require a supported AMDHSA metadata note. Both patch entry points enforce this binding. Tests may skip that gate through `InstrumentorTestAccess` to inspect a plan or construct the wrapper themselves; the prologue planner's validation still runs.

`kMaxProbeArgVgprs` is 24 single-dword arguments, the largest measured tensor sampling callback. The calling convention fills `v0` upward through `v30` and reserves `v31` for the packed workitem ID. The destination kernel must own every argument VGPR.

**Emission.** `emit_probe_call()` writes the values with `v_mov_b32 vN, <literal>` (or `v_mov_b32 vN, <sgpr>` for a register-sourced slot, anchor `EXEC` or entry storage, which costs one word rather than two) **inside the full-mask window**, after the spill prologue and last before the call is set up. Three things fix that position:

- It follows the spill prologue, so an argument VGPR that was live at the anchor is already stored. The prologue ends in a store-completion wait, so the store has finished reading the register before the `v_mov` overwrites it.
- It runs under `EXEC = -1`, so the argument is defined in *every* lane. Written under the anchor mask instead, the inactive lanes would keep whatever the guest left in that register, and a probe reading an argument through an EXEC-independent op — `v_readlane_b32` of a fixed lane, or anything it runs after widening EXEC itself — would see stale data.
- `v_mov_b32` writes no SCC, so it cannot disturb the save/restore pair straddling it.

Passing any argument therefore opens the full-mask window even on a site that spills nothing, which costs the EXEC save/restore pair and the window's EXEC toggles. It also makes an argument-passing plan arch-dependent: reserving the EXEC temp resolves a per-arch operand code, so unlike a bare no-argument plan it cannot be built without `plan.arch`. An immediate argument adds two words to `planned_envelope_word_count` and a register-sourced one adds a single word, so the existing plan/emit drift guard covers them.

**The argument VGPRs are builder clobbers**, which is what routes a live one into the spill set. They are the one builder clobber not *chosen* dead — the ABI fixes them — so unlike the envelope's SGPR temps they can collide with a live value, and the site's `will_spill` decision has to account for them or a spilling site would skip the EXEC save that bracketing the stores requires.

The declared count, the source list, and the mask policy are recorded on the `ProbeCallable`, not on the key, which is `(probe object, symbol)`. They describe the one copied body, so two points naming one symbol and declaring it differently are one probe declared twice: the second declaration is rejected rather than resolving a second, byte-identical body ahead of every trampoline. Whichever point resolves first supplies the declaration — a body reveals none of these three, so the diagnostic names the conflict rather than blaming the later point. Immediate values and source VGPR indices stay per-site.

### Register requirement

The probe's calling convention fixes the **link pair** at `s[30:31]` (`AmdGpuFuncReturnS30S31`): `s_swappc_b64` writes the return address there and the body's `s_setpc_b64 s[30:31]` reads it back. It likewise fixes the **argument VGPRs** at `v0` upward. The planner additionally picks a dead, even-aligned **target pair** (holds the materialized address) and a dead **SCC temp** from the anchor's liveness. All of these must be *granted by the kernel's allocation*: the link pair by `.sgpr_count`, the target pair and SCC temp by `ordinary_sgpr_bound` of it, the argument VGPRs by the ordinary-VGPR bound, since an index at or past it is unallocated or aliases an AGPR.

The planner also reserves, from the same dead-SGPR pool bounded by `ordinary_sgpr_bound(plan.arch, plan.kernel_sgpr_count)` (below a CDNA kernel's special-register tail), a temp per preserved special register (an even pair for EXEC/VCC, a single for M0) and — for SGPR spills — a bridge VGPR from the kernel's ordinary-VGPR range (`min(kernel_vgpr_count, accum_base)`, so it can never alias an AccVGPR). The EXEC temp is required when `preserve_exec || needs_full_mask`: the caller may request it, and the full-mask window for spills, argument writes, or `force_full_exec` also requires it to retain the anchor mask. These are builder requirements; the production caller's preservation policy is described in [Special state](#special-state-preservation).

By default the kernel must already allocate the link and temporary registers;
existing hardware smoke fixtures are padded for that policy. A client may instead
supply `InstrumentationOptions::register_growth` with validated
`OriginalRegisterCounts`. Kernarg sizing comes
from the descriptor and wrapper layout, not the register-growth request.
DBI then plans bounded SGPR/VGPR allocation and
register backups and includes ABI input padding. `CodeObjectPatcher` updates
the matching kernarg size, private-segment size, register metadata, and descriptor
as one operation, rejecting missing fields or insufficient integer widths before
either changes. Analysis-specific
admission stays with the client. `DeclaredRegisters` preserves every originally
declared GPR; the default preserves live values. Growth rejects AGPR guests and
non-enumerable register uses, and never enables scratch. Scratch growth, including
the default spill path, also requires a supported
resource note; it is committed with wrapper/register edits after text replacement.
Metadata failure emits no ELF or site map. Resource policy fails closed when the probe body reads a register its convention does not supply, when the link pair is live without a register backup, when a site passes more argument dwords than `kMaxProbeArgVgprs`, when the argument VGPRs fall outside the kernel's ordinary-VGPR bound, when a site passes arguments but no single kernel descriptor was discovered to derive that bound from, when a non-empty `probe_args` accompanies an inline-nop point, when no dead target pair or required temp is available within the kernel's ordinary SGPRs, when the probe clobbers FLAT_SCRATCH (the spill store/load depend on it), when the kernel has zero scratch or is one of several kernels, when a spill offset exceeds the arch's scratch-offset field, (for SGPR spills) when no dead bridge VGPR exists in the ordinary-VGPR range, or (for AccVGPR spills) when the target has no AccVGPR file (`arch_has_accvgpr` is false) or an AccVGPR index falls outside the descriptor-derived accumulator window (`kernel_vgpr_count − accum_base`). The spill set itself is `instrument_clobbers ∩ live_at_anchor` and is spilled, not rejected.

---

## Kernel-entry prologue and framework storage

A probe at an arbitrary site cannot be handed a runtime value, because no register holding a launch value survives that far: the kernarg segment pointer is dead within a handful of instructions in every compiled kernel measured. A value a probe needs must therefore be captured at kernel entry and parked where per-site register selection cannot take it. That is what `code/patch/entry_prologue.h` provides, and `ProbeArgSource::LogBufferPtrLo` / `LogBufferPtrHi` are what read it back.

### Reserved storage

`plan_dbi_entry_storage` picks one aligned run of `kDbiEntryStorageRegisters` (4) SGPRs: a **persistent pair** written at entry and read at every later site, plus an **entry-only temp pair** live just inside the prologue. Four rather than two because the prologue restores the guest's kernarg pointer, which needs somewhere to stage the reload; dropping the restore would free the temp pair without re-opening storage selection.

The floor is `dbi_entry_storage_floor`: `explicit_ordinary_sgpr_bound` at the kernel's wave size over every block reachable from the entry, folded with the descriptor's user-SGPR block and its enabled system SGPRs. It is **deliberately not `COMPUTE_PGM_RSRC1`'s SGPR count**, which is an allocation total whose tail can hold VCC, flat scratch, XNACK and granularity padding, so starting there can land in special-SGPR territory. The run must fit the kernel's existing allocation, below `ordinary_sgpr_bound` (which excludes the CDNA special-register tail); the default policy does not grow it, and a kernel with no room fails closed. The explicit growth policy plans storage and the enlarged allocation together.

`explicit_ordinary_sgpr_bound` walks explicit operands, so it cannot see an M0-displaced scalar write. `plan_dbi_entry_storage` therefore fails closed on any `s_movrel*` in the kernel (`accesses_sgprs_indirectly_via_movrel`). DBT's `reserve_cdna3_virtual_lds_base_sgpr_pair` derives its floor from the same scan and does not apply that gate.

**Storage avoids what the probes clobber.** `compute_probe_reserved_registers` unions every probe body's ordinary clobbers with the link pair each returns through, and that set constrains selection. Unioned over *every* probe on the object, not only the ones reading the pointer, because the pair has to survive from entry to each later site either way. Without it, a probe whose body happened to use the chosen pair would fail at its every site with nothing the caller could do, since a body's clobber set is a property of the body rather than of the anchor.

### Prologue words

`build_dbi_entry_prologue` emits, for storage `s[res:res+3]` and kernarg pair `s[karg:karg+1]`:

```
s_load_dwordx2 s[res  :res+1], s[karg:karg+1], payload_offset
s_load_dwordx2 s[res+2:res+3], s[karg:karg+1], original_ptr_offset
s_waitcnt lgkmcnt(0)                  ; s_wait_kmcnt 0 on RDNA4
s_mov_b32 s[karg  ], s[res+2]
s_mov_b32 s[karg+1], s[res+3]
```

Both loads precede the restore because the CP delivers a pointer to the rocjitsu wrapper and the restore overwrites it, after which nothing in the wrapper is reachable. The temp pair exists because the second load cannot name the kernarg pair as both destination and address. The wait sits ahead of the **restore**, not merely ahead of the reads below it, because the restore writes the SBASE both loads are still in flight against.

The kernarg pair is the loads' address operand while the storage pairs are their destinations, so the two ride different SMEM fields of different widths (`kMaxSmemSbase` 126, `kMaxSmemSdata` 127) and are range-checked against the field each actually occupies.

### Placement

`Instrumentor::plan_entry_prologue` places the prologue in a stub in the cave, ending in an `s_branch` to the kernel's original entry, and `CodeObjectPatcher::redirect_kernel_entry` points the descriptor's `kernel_code_entry_byte_offset` at the stub. The original entry keeps its bytes, so it is an ordinary anchor and a point on it runs after the prologue. The cave becomes `[probe bodies][s_nop padding][entry stub][trampolines][code-end padding]`. Hardware takes the entry address shifted right by 8, so the padding (`padding_for_residue` / `append_nop_padding`, shared with DBT's launch stubs) gives the stub the original entry's 256-byte residue; `.text` grows in place, so the stub is as aligned as the entry. The padding is unreachable, since the probe bodies ahead of it end in their return. DBT's `append_relocated_kernel_text` is not reusable here: it builds a fresh `.text` around a relocated body, and DBI patches in place.

### Launch prefetch

On GFX11 and later a wave prefetches `INST_PREF_SIZE` 128-byte instruction-cache lines from its entry at launch. On gfx1201 hardware a prefetch past the loaded code object is a fatal page fault, although no instruction reaches those bytes. The compiler sizes the field for the original entry, so from the stub, near the end of the patched `.text`, it can reach past the object. `CodeObjectPatcher::redirect_kernel_entry` therefore lowers it to the lines from the stub's line to the end of the code, rounded up as LLVM rounds the function's own size, and never raises it. The Instrumentor passes the end of its appended code (with explicit-entry requests, the end of the last entry's cave, since later caves follow each stub), so the prefetch stops inside the code-end padding. An unmoved entry keeps the compiler's value.

gfx1250 gets the same rule. `Gfx1250PreservesSourceInstPrefSize` guards kernels that fail when part of their body falls outside the prefetch; the clamp keeps all code after the entry inside it. The simulator does not prefetch, so the rule is checked on the descriptor: `CodeObjectPatcher.RedirectKeepsTheLaunchPrefetchInsideTheCode`, `InstrumentorKernelBoundary.TheEntryStubPrefetchesOnlyThePatchedCode`, `InstrumentorDisjointEntries.BothSelectedEntriesHaveIndependentBootstrapResourcesAndMaps` for explicit-entry requests and, for gfx1250 B0-to-A0, `BinaryTranslatorE2E.Gfx1250MovedLastKernelPrefetchesOnlyItsCode`.

The prologue is **not idempotent**: a second run would load through the guest kernarg pointer the first run restored. Dispatch is the only way into the stub, so a loop, call, rewritten return, or indirect jump that reaches the original entry runs guest code only. The simulator does not check the entry's alignment, so the 256-byte residue is asserted statically.

### The kernarg wrapper contract

The instrumentor writes a `.rocjitsu.kernarg` record for the kernel under variant
`kDbiKernargVariantName` (`"dbi"`) with one payload named
`kDbiEntryPayloadName` (`"dbi-log-buffer"`). A `CallerSuppliedWrapper` runtime
passes that record's `original_kernarg_size` and payload size and alignment to
`make_kernarg_extension_layout`. The prologue uses the same original extent and
payload layout for its load offsets. The instrumentor resolves the original
extent from the kernel's named AMDHSA metadata before writing the record and
building the prologue, whether the source descriptor's `kernarg_size` is zero
or nonzero. A nonzero descriptor size must agree with the metadata; zero
leaves the extent unspecified. For a metadata extent of 176 bytes, the saved
original pointer is at byte 176 and the 8-byte DBI payload is at byte 184.
The wrapper copies the original argument bytes at the start to preserve source
kernarg offsets.

Records are keyed by `(kernel_name, variant_name)` within one serialized
payload. The loader-side reader stops at the first section of this name, so
the instrumentor refuses an object that already carries one.

With `CallerSuppliedWrapper`, the instrumentor grows descriptor `kernarg_size`
to the shared wrapper layout and updates the corresponding metadata through the
shared code-object editor. ConSan's
runtime allocates and initializes that wrapper and retains it through completion.
Without a binding, both patch entry points refuse entry-storage arguments. Tests
that skip the gate without declaring a binding retain the original size and may
hand the CP a wrapper directly. Skipping the gate does not allocate or initialize
that wrapper.
`EntrySgpr`, `EntryTtmp`, and `EntryVgprLane0` share up to two snapshot slots in the prologue's
temporary SGPR pair after kernarg restoration. Each slot holds an original SGPR,
TTMP, or lane-zero VGPR value. These slots then become persistent and are excluded
from every call envelope, just like the pointer. The source must fit the original
guest allocation or the descriptor's enabled scalar entry-input range, even when
instrumentation grows the register file. This includes hardware input padding
that the metadata's used-register count need not cover.
With register growth, metadata counts are capped at the original descriptor's
ordinary bounds before admitting snapshot sources: the SGPR total can include
the special-register tail, and the VGPR total can include an accumulator window.
Enabled scalar hardware inputs remain admissible beyond the metadata count.
TTMP sources use their separate 0..15 index range and do not reserve ordinary
SGPR allocation.
`EntryTtmp` is supported only on RDNA4 and CDNA5, whose user shaders can read
TTMP0-15 without trap-handler privilege. Other targets are rejected during
planning; in particular, a CDNA4 unprivileged TTMP read would silently return
zero instead of the requested launch value.

`AnchorVgpr` sources are parallel copies made before constants or scalar-sourced
argument writes. The builder orders overlapping copies and breaks cycles with a
dead VGPR. Observed sources participate in resource exclusion even if the guest
itself no longer uses them. Each observation is a read at its selected point in
the effective CFG: after the anchor for AfterInst, before it for ordinary sites,
including when a replacement deletes the last guest read. Liveness
propagates that read backward to earlier probes until a definition is proven to
execute and overwrite every lane. A VSKIP-affected instruction can end that range
only where VSKIP is proven clear, including when its result is an SGPR or an
AccVGPR. The forward proof uses the same scoped edges as liveness, merges clear
dispatch entries with backedges, and treats unknown entries, possible enables,
and calls conservatively. Explicit clears can restore the proof. Partial or unknown EXEC remains conservative;
EXEC precision is disabled for unmodeled calls, transfers, or descriptor entries.
Dispatch-only KernelEntry reads are local to their entry probe, rather than reads
on guest backedges. CDNA3/CDNA4 kernarg-preload descriptors retain conservative
EXEC liveness: firmware may dispatch at entry + 256, whose mask cannot inherit
instructions in the skipped prefix. Both dispatch paths are explicit external
CFG roots, bounded by the original text; firmware entry discovery starts with
fresh register facts even when the software prefix falls through. Dispatch-clear
MODE state still merges with guest backedges. Adding a queued point invalidates
the cached liveness.
Sources must fit the original ordinary VGPR allocation before register growth;
growth also reserves observed inputs beyond the original metadata's used count.
Register-backup destinations must avoid live values,
probe clobbers, fixed argument/link registers, and persistent entry storage.

`kernarg_segment_ptr_slot` and `CommandProcessor::init_wavefront_regs` walk the user-SGPR enable-bit order independently, and the CP interleaves register writes with its walk so it cannot call the helper. `tests/dbi/kernarg_sgpr_slot_test.cpp` dispatches every combination to pin the agreement; a drift would have the prologue load from an unrelated pair with no fault and every unit test still green.

### Fail-closed list

Each aborts the whole patch with its own diagnostic. Those raised while planning the prologue and its stub also name the probe that required it, since nothing in the kernel asked for one and the message would otherwise read as unprompted:

- the kernel preloads kernargs (`kernarg_preload != 0`). A CDNA3/CDNA4 kernel compiled with preloading has two hardware entries 256 bytes apart. Redirecting the descriptor to the stub would put the firmware entry 256 bytes past the stub, inside the cave; supporting it needs a second stub, as DBT's preload launch stubs have. Preloading is opt-in, so no realistic workload pays today
- a multi-kernel code object, or no discovered SGPR allocation
- a descriptor with no `ENABLE_SGPR_KERNARG_SEGMENT_PTR`
- a kernel entry that does not decode
- a code object that already declares a kernarg extension
- a stub out of `s_branch` range of the kernel entry
- any `s_movrel*` in the kernel
- any `LogBufferPtr*` argument at all, unless a test skips the patch gates
- no aligned run left after excluding the probes' clobbers
- storage that is misaligned, out of SMEM field range, not one contiguous run, or overlapping the kernarg pair
- a wrapper offset past the target's SMEM immediate range

---

## Testing

- **Unit (`tests/patch/instrumentor_test.cpp`):** Validator coverage (each rejection path on synthetic anchors, including the bounds-overflow regression for `is_relocatable_anchor`), inline-nop plan guardrail, `make_trampoline_plan`, end-to-end `patch()` on a synthetic ELF (expected anchor splice + trampoline layout + reparse), a decoded round-trip of every word in the emitted trampoline, the probe-call path (probe body copied once and the trampoline call targets it; a 12-byte RDNA4 store probe copied word for word once its SGPR base is defined, and refused naming `s2, s3` when it is not; an RDNA4 image-store probe refused even with its decoded operands all supplied), the spill formula, per-class spill planning (`plan_vgpr/sgpr/acc_spills` — ascending slots, class/arch/offset-cap rejections, the kernel-VGPR-count bridge bound), the drain ordering (`expect_drain_before_store` / `expect_drain_after_return`), EXEC/VCC/M0 preservation (incl. unconditional EXEC/VCC), the GFX9 wait-state pad after an SGPR or M0 restore (counted over the decoded cave: exactly 5 after the `v_readlane` with no reload, with one reload, and with two reloads and no `s_nop`; exactly 1 after the M0 restore; one `s_nop` sized by the larger shortfall when both restore; none on RDNA4), the probe declaration contract (two points disagreeing on argument count, argument sources, or mask policy are each rejected; two points agreeing on all three share one copied body; two points differing only in their immediate *values* also share one body while each trampoline materializes its own constant), the Wave32/Wave64 `AnchorExecHi` pair (rejected on a Wave32 kernel, accepted on a Wave64 one), a probe call in a code object whose kernels mix Wave32 and Wave64 (rejected; two Wave32 kernels are the control), and the fail-closed cases (FLAT_SCRATCH clobber, zero-scratch, SGPR temp past the kernel allocation, arguments past the kernel's ordinary-VGPR bound). For the entry prologue: the orchestrator-level gates (including a fifth log-buffer argument that a wider kernarg-kernel VGPR window admits and the default allocation refuses), the cave layout (the descriptor enters at a 256-byte-residue stub after `s_nop` padding; the stub holds both loads at the declared offsets, the restores, and the wait ordered ahead of them, with the storage pair recovered from the argument `v_mov` so the assertion is that the prologue wrote the pair the site reads, and ends in a branch to the untouched entry), a point on the entry composing with the prologue (the entry is spliced and the stub branches to it), a stub keeping a nonzero entry residue, an unanchorable entry left in place, the stub's branch-range boundary (a `.text` just short of 128 KiB whose alignment padding either keeps the stub in range or pushes it out, the latter rejected with no ELF), the `.rocjitsu.kernarg` round trip, and three storage-selection cases: the run moves off a probe's clobbers, exhausting every aligned run fails closed, and the exclusion covers a probe that never reads the pair.
- **Spill sim e2e (`tests/dbi/dbi_spill_sim_test.cpp`):** Runs the full `s_swappc` envelope + spill bracket through `DbiSim` and reads back registers after execution, each with a negative control that nops the restore. Fixtures cover VGPR, SGPR (VGPR-bridged), two-SGPR, reused-spilled-bridge, AccVGPR (CDNA), combined VGPR+SGPR+ACC, EXEC preserve (wave32 partial mask), full-mask EXEC-widen spill, and probe-runs-under-anchor-mask — parameterized across **CDNA3, CDNA4, and RDNA4** (AGPR is CDNA-only).
- **Mask sim e2e (`tests/dbi/dbi_mask_sim_test.cpp`):** Covers the `force_full_exec` policy. The kernel narrows `EXEC` before the anchor (`s_mov_b64 exec, 3`), which is what makes the policy observable at all. A probe writing a sentinel into a dead observation VGPR reaches lanes 0..1 under the default policy and every lane under `force_full_exec`, so the two cases are each other's control. That pair runs in two envelope shapes: with no arguments the full-mask window never opens, so the masked probe inherits an untouched `EXEC`; with an argument in a live `v0` the window opens, `v0` spills, and the masked case additionally exercises the anchor-mask restore that `force_full_exec` is defined by skipping. Mask-as-value cases pass `AnchorExecLo` (all targets) and both dwords (Wave64 only, asserting `{3, 0}` against a preset register so the zero high dword is not vacuous), and the Wave32 target asserts the `AnchorExecHi` rejection instead — which is what makes its Wave32 descriptor load-bearing rather than decorative. A further pair covers a probe that narrows `EXEC` and returns without putting it back, at a site with a live argument VGPR: the post-call re-widen is the only thing that lets the spill reload reach the lanes the probe switched off, and no other probe here exercises it (they all return with `EXEC` already `-1`, where the re-widen is a no-op). Two negative controls, each nopping one `exec, -1` write: without the opening widen the full-exec probe falls back to the anchor's lanes, and without the re-widen the reload strands every lane the probe switched off. Parameterized across **CDNA3, CDNA4, and RDNA4**.
- **Wave32 sim e2e (`tests/dbi/dbi_wave32_sim_test.cpp`):** The only suite that executes Wave32 (`DbiSim::set_wave32_dispatch()`). An RDNA4 kernel saves `EXEC` in `s1` and narrows it; after the anchor it compares into `s0` with `v_cmp_eq_u32_e64`, restores `EXEC` from `s1`, and writes `v3` on every lane. A Wave32 compare writes only `s0`. Liveness that took it to write `s[0:1]` would free `s1` for the call envelope's temps, and the restore would bring back the envelope's value, so the test requires every lane to have written `v3`. A second kernel holds a value in `s3` across a call to a probe that compares into `s2`; the probe's clobbers leave `s3` out, so the call does not spill it (the kernel has no scratch), and every lane must read the value back from `s3`. RDNA4 only.
- **Argument sim e2e (`tests/dbi/dbi_arg_sim_test.cpp`):** Runs a probe call that passes an argument at an anchor where the argument register `v0` is *live*, so one execution covers the whole chain — argument VGPRs into `builder_clobbers`, into the spill set, argument write, probe read, restore. Asserts both halves out of one dispatch: the probe received the value the site passed, and the guest's `v0` survived carrying it. Negative control nops the two `v_mov_b32 v0, <literal>` words and requires the probe to read the guest's value instead. Parameterized across **CDNA3, CDNA4, and RDNA4**. Shares `test::DbiSim` (`tests/dbi/dbi_sim.h`) with the spill suite; note that harness dispatches its own descriptor with the target fixture's SGPR allocation and 256 VGPRs, so the VGPR ownership gates are exercised at patch time.
- **Entry-prologue sim e2e (`tests/dbi/dbi_entry_prologue_sim_test.cpp`):** The only suite that *runs* the prologue. Two kernels, because its two halves are observed differently. The delivery kernel destroys the kernarg SGPR pair before the anchor, which is what makes the reason for the prologue observable rather than assumed: a probe that still receives the payload pointer received it from the framework's storage and not from a register that happened to survive. Emitting the argument from the kernarg pair instead of the reserved pair fails it on all three targets. The restore kernel reads the pair back into VGPRs after the anchor, which both observes the restore and keeps the pair live there, since dead registers are what the call envelope takes for its own temps. Two negative controls: nopping the payload `s_load_dwordx2` must stop the pointer arriving, and nopping the two restore moves must leave the guest seeing the CP's wrapper pointer. Call-and-return variants of both kernels put an `s_call_b64` to a helper returning through `s_setpc_b64` ahead of the anchor, so the storage and the restored kernarg pointer are shown to survive a call and an indirect return. Entry-point variants put the site on the entry itself, so the stub's branch runs into the entry's spliced trampoline. Re-entry variants come back to the original entry once, through a loop backedge, through a helper that rewrites its return address, and through a plain indirect jump built from `s_getpc_b64`, and assert the same two values plus the pass count, so the prologue is shown to run once. Two negative controls: sending the backedge to the stub instead must disturb the guest's kernarg pointer in a kernel that still completes both passes, and dispatching at the original entry must not deliver the payload. `DbiSim::set_entry_offset` is what dispatches at the stub. The wrapper image is built through `write_kernarg_extension_wrapper`, so the offsets loaded from are the ones a runtime would write. Parameterized across **CDNA3, CDNA4, and RDNA4**, though this suite dispatches Wave64 on all three; the prologue is pure scalar, so nothing here turns on the executing wave size. **No nop-the-wait control:** the simulator retires scalar loads synchronously, so it would fail to fail. Separately, `build_s_load_dwordx2` always sets RDNA4's SMEM `soffset` to NULL, so although the model reads that field nothing exercises a non-NULL value. Both need hardware.
- **CP kernarg placement (`tests/dbi/kernarg_sgpr_slot_test.cpp`):** Pins `CommandProcessor::init_wavefront_regs`'s user-SGPR walk against `kernarg_segment_ptr_slot` by dispatching all eight combinations of the properties preceding the kernarg pointer. Each case writes the expected slot as a literal and asserts both sides independently, so neither computes the other; a ninth case checks the adjacent pairs are clear. A consistency check between two in-tree copies of the AMDHSA contract, not a conformance check against hardware.
- **DbiSim memory (`tests/dbi/dbi_sim_memory_test.cpp`):** Pins the test-local global load/store encoders (`tests/dbi/global_memory_builders.h`, dword through dwordx4) against llvm-mc on CDNA3, CDNA4, and RDNA4, plus three guards: the CDNA offset field, the even base gfx942 and gfx950 require of a multi-dword VGPR tuple, and an SGPR base pair that is even and within the target's ordinary SGPRs (llvm-mc rejects an odd base and the simulator does not; past the ordinary SGPRs the field names a special register, RDNA4's `off`, or wraps to `s0`). A copy kernel then moves a word seeded with `DbiSim::write_memory` to a second address, read back with `run_and_read_memory`; the negative control replaces the store with `s_nop`s and requires the destination to stay zero, so the read-back is shown to observe the kernel's store rather than the seed. A `DbiSim` runs only its first dispatch, so a second dispatch on the same instance reads back nothing even when its kernel would halt, and a kernel that never halts reads back nothing. Each case runs on **CDNA3, CDNA4, and RDNA4**.
- **Log-record sim e2e (`tests/dbi/dbi_log_record_sim_test.cpp`):** Runs a hand-built probe (`tests/dbi/log_record_probe.h`) that writes one `RjLogRecord` per call into the log buffer the entry prologue delivers, then drains the buffer through `LogBuffer::validate()` and `drain()`, so the records are read by the host's own reader. Covers the launch mask, a partial guest mask (lane count and first lane; on Wave64 every lane is in the high dword), a zero guest mask under `force_full_exec` (count 0, `writer_lane` `0xffffffff`), two sites sharing one copied body, each recording its own offset, and one site in a loop recording each of its executions in successive slots until the ring is exactly full. The negative control drops `force_full_exec` at the zero mask and requires the buffer image to be byte-for-byte unchanged, since every load and store the probe issues is then switched off. Lane 0 still carries the buffer pointer, written under the full mask before the guest's mask is restored, so the probe's base is the buffer and a store that escaped the mask would land in the image. `tests/dbi/log_record_probe_test.cpp` checks the probe's declared register footprint, including that it never writes `EXEC`; `tests/dbi/scalar_builders_test.cpp` pins the encoders it shares with the other sim tests (`tests/dbi/scalar_builders.h`) against llvm-mc. Not established: store ordering and the probe's waits (the simulator completes memory operations synchronously), its hazard handling (instruction spacing on GFX9, `s_wait_alu` on RDNA4; the simulator models no hazards, so the static test pins the RDNA4 waits where LLVM places them), Wave32 execution (this suite's RDNA4 cases are Wave32 at patch time only), and three things the production producer contract requires that the test probe deliberately omits: an atomic slot claim (it claims with a plain load and store from a single wave), drop-newest on a full ring with `overflow_count` (the loop stops exactly at capacity), and checking the buffer header's `abi_version` and `record_size` before writing. Each case runs on **CDNA3, CDNA4, and RDNA4**.
- **Unit (`tests/patch/entry_prologue_test.cpp`):** The storage planner and the prologue words on their own: the floor rule (operand scan vs ABI block, disabled workgroup dimensions), run placement above the floor and below the reserved link pair, the emitted word vector, and the rejections the orchestrator never reaches -- kernarg preload, a non-contiguous run, a run overlapping the kernarg pair, an odd or out-of-field pair base, and a wrapper offset past the target's SMEM immediate. Also the one case where the kernarg pair is not at s[0:1], which is what keeps the SBASE plumbing honest.
- **Unit (`tests/code/kernel_descriptor_scan_test.cpp`):** Single-kernel scan, and the malformed-ELF rejections (unterminated `.kd` name, section-header-table / symtab-range overflow, descriptor crossing its owning section).
- **Unit (`tests/patch/trampoline_builder_test.cpp`):** Builder byte-layout contract, branch math, arch-honoring opcode selection, INT16 limit boundary cases.
- **Unit (`tests/patch/instruction_builder_test.cpp`):** `compute_sopp_branch_simm16` boundary / alignment / overflow / negative-unaligned-delta.
- **Unit (`tests/patch/vector_builder_test.cpp`):** `build_v_mov_b32_imm` and `build_v_mov_b32_src` encoding across all ten AMDGPU targets (including the `vdst` boundary cases), non-AMDGPU rejection for both, `build_v_mov_b32_src`'s rejection of the 32-bit literal `src0` code and CDNA5 selector 254 (64-bit literal), and the 32-bit literal `src0` code pinned against every generation's operand table. Result and optional-diagnostic checks verify one diagnostic per rejected call and no diagnostics on success, including CDNA1 LDS-direct encoding.
- **Unit (`tests/patch/probe_symbol_test.cpp`, `probe_callable_test.cpp`, `probe_clobber_test.cpp`):** Probe symbol resolution (missing / duplicate / undefined / non-executable / zero-size rejection), `ProbeCallable` construction (including a 12-byte RDNA4 global store accepted, an RDNA4 scratch load rejected, RDNA4 image instructions (VIMAGE and VSAMPLE) rejected because their decoders do not name the address registers they read, and an instruction running past the body rejected as truncated), and the clobber summary (the `rj_nop_probe` summary is empty with no special state; a 12-byte RDNA4 load reports its destination and not its address registers; an RDNA4 compare into `s2` reports `s3` only at Wave64).
- **Unit (`tests/patch/probe_live_in_test.cpp`):** Probe input footprint — `v31` read cold is reported, the same body defining `v31` first is not, a def under a forward branch (which a linear scan would miss) is reported, scalars both ways, the link pair excluded — the declared-argument cases (the same body accepted at count 1 and rejected naming `v0` at count 0; an argument beyond the count named; a declared-but-unread argument accepted) — a 12-byte RDNA4 global store (offset, data and base registers reported; the two declared arguments removed; nothing left once the body defines the base) — plus every fail-closed path: unknown convention, gfx1250 without a zero-bank proof, relative / GPR-indexed VGPR access, multi-`.text` probe object, symbol outside `.text`, body ahead of its section, missing decoder, undecodable `.text`, and an entry that starts no block.
- **Probe fixture (`tests/dbi/probe_fixture_test.cpp`, gated on `HAS_PROBE_FIXTURES`):** Resolves `rj_nop_probe` in the real amdclang++-compiled gfx90a device ELF, confirms the body returns via `s_setpc_b64 s[30:31]`, builds the callable, and checks the clobber summary. Also pins the argument ABI against the compiler with `rj_arg_probe`: declared at count 1 the residual live-in set is empty, and at count 0 the same body reports `v0` — so a toolchain that placed argument 0 elsewhere would fail with the register it chose. No GPU required.
- **Static DBI smoke (`tests/dbi/hsa_dbi_nop_asm_test.cpp`, `HsaDbiNopAsmCdna2Static`):** Loads a real compiled gfx90a `vector_add` ELF, runs `Instrumentor::patch()`, asserts the patched ELF differs from the original, decodes the anchor as `s_branch`, and confirms `.text` grew to hold the appended trampoline cave. No GPU required.
- **Hardware DBI smoke (`HsaDbiNopAsmCdna2Hardware`, gated on `HAS_CDNA2_GPU`):** Three tests on a real gfx90a GPU — patched ELF loads + validates via HSA; dispatched kernel produces bit-identical output to the original (the inline-nop placeholder is a no-op); a *sabotage* test overwrites the trampoline's `s_nop 0` with `s_endpgm 0` and asserts the kernel actually fails, proving the GPU genuinely executes the trampoline path rather than silently bypassing the splice. `hsa_init` / `hsa_shut_down` and agent enumeration run once per suite via `SetUpTestSuite` / `TearDownTestSuite`; the agent is located by matching the target's `DbiTargetParams::isa_substring` against the HSA ISA name, so the same fixture binds to a real GPU or to whichever agent the CLI launcher supplies.
- **Static probe-call smoke (`tests/dbi/hsa_dbi_nop_probe_test.cpp`, `HsaDbiNopProbeCdna2Static`, gated on `HAS_PROBE_FIXTURES`):** Instruments the register-padded `vector_add_probe` kernel with a probe call to `rj_nop_probe`, then asserts the patch shape — anchor decodes as `s_branch`, `.text` grew, the copied probe body matches the resolved body and ends in `s_setpc_b64`, and the trampoline contains the `s_swappc_b64` to it. No GPU required.
- **Hardware probe-call smoke (`HsaDbiNopProbeCdna2Hardware`, gated on `HAS_CDNA2_GPU`):** Load + validate; dispatch the probe-call-patched kernel and confirm bit-identical output to the original (the no-op probe is transparent); a *sabotage* test overwrites the copied probe body's first word with `s_endpgm` and asserts the wave terminates, proving the `s_swappc_b64` genuinely transfers control into the body. **Preconditions:** these dispatching cases require the [register-padded fixture kernel](#instrumentation-flow-probe-call) *and* the SMEM SBASE operand decode fix in the branch's base; without both the probe-call wave hangs the GPU.
- Run with `build/tests/rocjitsu_tests`, `build/tests/hsa_dbi_nop_asm_test`, and `build/tests/hsa_dbi_nop_probe_test`.

Replacement/probe simulation in `tests/dbi/dbi_replacement_sim_test.cpp` checks
replacement-only inputs and cross-site definition deletion with independent
memory sentinels and missing-restore/replayed-original corruption controls.
ConSan input qualification checks actual CFG cycles rather than address order: a
trampoline returning backward to an unvisited continuation is acyclic and accepted;
cycles remain rejected except for ConSan's qualified conditional single-block
workgroup-barrier loop. Native LDS access PCs must increase along every path
within an iteration; the qualified loop uses repeated epochs, preserving the analyzer's
static site-order contract. The topological walk propagates the maximum prior
native access PC through joins and rejects an incompatible access order without
changing capture/facts formats. Simulation and host analysis
do not establish physical FI-mutant execution or detector qualification.
