# ConSan: design and use

ConSan investigates memory conflicts in compiled AMD GPU kernels using native
ISA instrumentation. It inserts probes into a code object and diagnoses the
accesses observed when that instrumented kernel runs. Working on native
instructions makes the analysis follow the memory operations and active lanes
after source compilation, without requiring the kernel's source as input.

The implementation separates preparation, execution/capture, and diagnosis.
Prepared code can be inspected before an application loads it; the application
process supplies execution resources and saves observations; a separate tool
analyzes that saved evidence after the run.

The execution/capture runtime is a standalone ROCr HSA tools plugin,
`libhsa_consan.so`, loaded into the application through `HSA_TOOLS_LIB`. It
intercepts code-object loading and dispatch, supplies runtime bindings and
storage, and saves observations.

Currently, ConSan implements one bounded analysis of LDS, the memory shared
within a workgroup. It does not provide general GPU program coverage.

The simulator also provides a separate [race detector](race-detector.md) that
tracks in-flight memory events during simulated execution. ConSan obtains
observations from inserted native ISA probes and diagnoses saved captures.
Their evidence and supported operation sets differ, including when ConSan's
instrumented kernel runs through the simulator.

## Design

The three-stage split has three purposes:

- **Offline preparation:** Move program analysis, probe lowering, and rewriting
  out of application startup, so transformed code and resource requirements can
  be inspected before the application runs.
- **Execution and capture:** Reuse a prepared artifact for matching original
  inputs. The runtime supplies values known only at launch time and handles
  execution and capture.
- **Offline diagnosis:** Replay saved evidence in an independent analyzer.
  Diagnosis can evolve separately from application execution, within the saved
  evidence's contract.

```text
             Original code object + target/selected entries
                              |
                              v
+------------------------------------------------------------+
| 1. Offline preparation (compiler)                          |
|                                                            |
| Decode/qualify -> probe/resource planning                  |
|                -> rewrite/relocate/validate                |
+------------------------------------------------------------+
                              |
                  prepared.hsaco + facts.bin
                              |
                              v
+------------------------------------------------------------+
| 2. Execution and capture (HSA plugin + GPU)                |
|                                                            |
| Application loads original -> match/verify/load prepared   |
| Application dispatch -> bind wrapper/context/report        |
| Prepared kernel + probes -> observations/loss/status       |
| Completion/visibility -> forward application completion    |
| Owning host snapshot -> writer -> explicit finish          |
+------------------------------------------------------------+
                              |
                     Closed capture file
                              |
                              v
+------------------------------------------------------------+
| 3. Offline diagnosis (analyzer)                            |
|                                                            |
| Decode/qualify -> analysis checks -> render                |
+------------------------------------------------------------+
                              |
                     Findings + coverage
```

### Offline preparation

`rj_consan_prepare` classifies requested entries independently. With no `--entry`
options it inventories and attempts every entry in the original image. Repeated
`--entry` options restrict preparation to that explicit subset. For the LDS
profile, it first decodes the complete reachable code and checks its memory
semantics. An entry proven to have no LDS memory accesses needs no probes,
even when its ABI cannot be instrumented. Fixed LDS allocation alone is not a
proof: FLAT accesses can address LDS, and incomplete control flow, calls,
indirect transfers, or unclassified memory operations prevent certification.
Barriers alone do not require LDS probes. Execution tracing always requires
boundary probes and does not use this LDS-specific exemption. Applicability
and qualification share one parsed image across requested entries. The
aggregate image-copy budget applies to the entries passed to lowering.

Entries have three preparation dispositions: `instrumented`,
`no_probes_needed`, and `blocked`. A blocked entry remains native and
uncovered; other qualified entries can still be instrumented in the same
image. Schema 2 `preparation.json` records the original image SHA256, requested
scope, exact requested entries, all three counts, and each entry's stage,
reason code, instruction offset when available, and diagnostic. The legacy
`skipped` count equals `blocked`. A `no_probes_needed` entry includes a
versioned proof with decoded instruction count, covered code bytes, and a
digest of its reachable native code ranges. Its `requested_coverage` describes
the dispositions of explicitly requested entries. Capture coverage accounts
for any site, workgroup, or cell sampling applied during preparation. `inventory_entries`
counts every kernel in the original image; `not_requested` counts those outside
the request. These counts preserve that distinction even for native-only
results, which have no instrumented artifact facts. Invalid input
images, unknown or duplicate entry names, exhausted budgets, and failed binary
rewriting remain errors.

When preparation produces no instrumented entries, it succeeds with an
explicit `native_only` outcome and preserves the exact original bytes as
`original.hsaco`. The directory contains `preparation.json`, but no
`prepared.hsaco`, `facts.bin`, or `ready` marker. Configure that original image
through `RJ_CONSAN_NATIVE_IMAGES` in application mode; it is not a selected
artifact and produces no selected-execution capture or LDS verdict. Preparation
does not silently construct empty facts to represent analysis that never ran.
This can mean complete requested coverage when all requested entries have
absence proofs, or `not_performed` coverage when every entry is blocked. A
preparation proof is not an analyzer execution or an LDS race verdict.

Use `--require-all` when a test or workflow requires every requested entry to
be covered. Instrumented entries and `no_probes_needed` entries satisfy that
requirement; a blocked entry fails preparation before publishing an artifact.
The strict C++ `prepare_image()` API retains its existing behavior;
`prepare_image_best_effort()` returns the owning coverage report and optional
artifact. Binary rewriting and preservation validation use the same strict
implementation for all entries that pass qualification. If the combined set
exceeds the typed hardware branch-reach limit, best-effort preparation retries
entries in requested order, retaining the most recent fully validated artifact
and leaving an incompatible candidate native with its owning limit reason.
This is a compilation capacity decision; arbitrary rewrite, preservation, and
identity failures still fail the whole preparation. The strict API never retries
or publishes a partial selection.

Coverage degradation emits one warning summary, including with the default
log-groups-OFF build. Per-entry qualification details use the compile-time
`CONSAN` log group (`-DRJ_LOG_GROUPS=CONSAN`); the structured report is always
written regardless of logging configuration. Intentionally unrequested entries
do not count as skipped and do not generate degradation warnings.

#### All supplied application images

Use the application coordinator when a workload contains multiple code images:

```sh
python3 tools/consan_prepare_application.py \
  --prepare build/tools/rj_consan_prepare --target gfx1250 \
  --images-dir extracted-hsaco --output new-application-directory
```

It attempts all entries of every distinct `*.hsaco` in the supplied directory,
including helper kernels, and deduplicates identical image bytes. Additional
image paths can be supplied as positional arguments. This inventories the
provided images; it does not extract embedded code objects or discover images
that a future process might generate. Explicit `--entry` selection remains
available on the single-image compiler CLI. `--require-all` accepts proven `no_probes_needed` entries and makes any blocked
entry fail preparation before a launch catalog is published.

For the LDS profile, the coordinator forwards `--sampling-preset=NAME` to
`rj_consan_prepare` for each image. The compiler validates the preset name and
applies its [default sampling preset](#sampling-presets) when the option is
omitted. Use `--sampling-preset=max` to sample every admitted workgroup and
starting cell within the recorder limits.

`launch-environment.json` contains `RJ_CONSAN_APPLICATION_PROFILE=1` and
`RJ_CONSAN_APPLICATION_CATALOG=<absolute application.bin path>`. Add these two
variables to the application's environment alongside `HSA_TOOLS_LIB`. Catalog
configuration excludes the legacy artifact, selection-profile, native-images,
and capture-path variables. Installation validates bounded, checksummed catalog
records, exact original images, selected artifacts, profiles, and targets before
installing hooks. If catalog installation fails, the plugin prints an error and
exits the application with a nonzero status during HSA initialization.
An image absent from the catalog can run as its exact original after bounded
native metadata admission. The runtime warns once for that image identity; it
never treats an unlisted image as selected or supplies invented analysis facts.
Unsupported native metadata and exhausted retention budgets remain admission
errors. Images carrying the reserved `.rocjitsu.kernarg` prepared-wrapper section
are rejected as native inputs: their probes require a selected wrapper/context,
even when their identity is absent from the catalog. The immutable index describes `provided_application_images`, so aggregate
results explicitly leave `whole_application_coverage` as `not_established`.
Persisting owning coverage reasons for late images requires a runtime ledger.
The adapter currently binds one code image per HSA executable. Distinct images
and repeated loads use separate executables. Load transactions and finalization
retain both active and queued callers until their ownership is settled.

Each selected image has one capture shared by repeated loads of that same
image. Different images retain independent entry-key namespaces and execution
serials, and all captures share one application run identity. The collector
retains each snapshot's owning image through executable destruction and writes
it into that image's capture. Native-only images use their exact original bytes
and create no selected capture. Configured images that were never loaded create
no captures. A loaded but unexecuted image creates no executions.

An image can contain multiple qualified LDS scopes: each entry retains its own
no-synchronization, workgroup-barrier, or barrier-loop facts. Its selection
identity includes the per-entry scopes. Analysis renders an explicit
`native_lds_single_range_mixed_scopes` scope for these images. Mixing execution-trace and LDS
entries in one selected image remains invalid.

The owning `application.json` embeds every schema 2 preparation report, absence proofs, and blocking
reasons, plus relative capture paths. After the application finishes, run:

```sh
python3 tools/consan_analyze_application.py \
  new-application-directory/application.json --analyzer build/tools/rj_consan_analyze
```

The analyzer verifies each capture against its owning report and joins images
only when their run identities agree. Missing captures, selected entries that
were not executed, blocked or unrequested entries, and incomplete observation evidence remain
explicit coverage gaps. The aggregate `lds_analysis` says `performed` when
nonempty LDS executions were analyzed; execution-trace-only captures never
claim LDS analysis. The separate `lds_observations_present` flag records whether
those executions supplied any valid LDS memory observations. A legitimately
completed kernel whose memory operations were all masked off can therefore
report complete execution coverage and performed analysis with no observed LDS
accesses. A pinned test that must exercise a memory-observation path should
assert this flag as well as the analysis outcome. A successfully written report
returns exit 0, including reports with findings or coverage gaps. For CI,
`--fail-on-findings` returns 1 when race or collision findings are present, and
`--require-complete` returns 1 when provided-image coverage is incomplete. Both
options can be combined; either unmet condition returns 1 after writing the same
report. Invalid input or a failed child analyzer returns 2. These policy options
do not change preparation, capture, analysis, or the recorded coverage. Replay needs only
`application.json` and its capture files; it does not reread original images,
prepared images, or the runtime catalog.

For gfx1250 execution tracing, pointer-only entries may preload an even number
of at most 30 argument dwords. The wrapper stub restores those inputs through the
original argument pointer before snapshots or callbacks. The prepared descriptor
disables hardware preload and requests only the argument-pointer pair; the
original image remains unchanged. Enabled workgroup Y/Z inputs are retained in
their TTMPs; the application launch remains bounded to one dimension.

The compiler inventories the exact original image, qualifies each selected entry,
applies [site selection](#static-site-sampling), and plans probes, bootstrap and
resources. One transactional rewrite produces a coherent replacement that
preserves unselected native entries. Its artifact directory contains:

- `prepared.hsaco`: the instrumented code object.
- `facts.bin`: exact image and selection identities, an owning entry table with
  selected/native dispositions and ABI/resources, and each selected entry's
  site selection and instruction facts, including observation kind and width.
  Native rows retain their reachable code ranges for byte preservation checks;
  entry-address order does not determine ownership of intervening instructions.
- `ready`: a marker published after the artifact files close successfully.

The preparation tool embeds probe bodies compiled at build time for each
supported target/wave mode and lowers calls through the shared DBI framework.
Register counts and kernarg size in the prepared descriptor and AMDHSA note
are updated together by the shared code-object editor. Integer encodings may
widen into the existing AMDGPU note alignment padding without moving ELF
sections or load addresses. Missing fields or insufficient padding reject
preparation before artifact publication. ConSan keeps its own target, argument,
and launch admission checks. Unselected native entries can retain zero-byte
kernarg segments and zero SGPR/VGPR counts. Selected entries still require the
resources needed for instrumentation.

The compiled probes use [`DeviceWaveState`](../lib/rocjitsu/src/rocjitsu/code/patch/consan/wave_state.h)
for counters owned by each wave. State persists in runtime-owned memory across
probe calls until dispatch completion, so repeated execution does not depend on
values surviving in implicit registers.

### Execution and capture

The plugin matches the application's original object to the artifact and loads
the prepared replacement. At dispatch, the runtime supplies launch bindings and
report storage; GPU probes publish site identities, effective LDS addresses,
widths, and lane masks. An independent host snapshot lets GPU report storage be
reused while capture writing continues. Explicit finish drains these handoffs
and closes the capture.

A module binds every image entry after successful freeze. The actual kernel object
selects an entry binding; selected dispatches use that entry's original argument
ABI and prepared resource plan. Known unselected entries retain their original
packet, resources and completion signal and run natively. Unknown kernel objects
are rejected. In controlled execution mode, one module, a controlled queue,
nonoverlap and dedicated completion signals remain required, including for
native siblings.
For a bound symbol, the kernarg alignment query reports the maximum of the
original metadata alignment and ROCr's alignment, matching packet admission.

For V4–V6 LDS entries on the supported target/wave modes, the descriptor may
enable all three workgroup IDs with either workitem X or packed workitem XYZ.
Workgroup info must be disabled. On complete 1D dispatches, the Y/Z fields of
packed `v0` are zero, so its lane-zero snapshot gives the wave's first local X.
The original descriptor supplies workgroup X in TTMP9 and Y/Z in TTMP7 on
gfx1201 and gfx1250. On gfx942, gfx950 and gfx1100 it supplies consecutive
system SGPRs for workgroup X, Y and Z.

Dispatches must also match an entry's nonzero `.reqd_workgroup_size`
exactly in all three dimensions. For example, when `mk_a` requires
`64x1x1`, a complete `32x1x1` workgroup is rejected even though it fits the
flat workgroup size limit.

Native siblings using a dynamic callstack can remain in the prepared image, but
the controlled runtime rejects their dispatches because it supports only the
static private-segment size.
Admission recognizes a native completion already visible to the application even
if the observer has not yet processed it. The observer retains its signal lease
until its wait returns, so callers still drain before releasing that signal.

The capture header owns the immutable image/entry facts. Each selected execution
references its original descriptor offset within that exact image. Guest probe
entry IDs remain local zero; host EntryKeys distinguish entries. Report generation
increases across all uses of a slot, including a change of entry. Native dispatches
are omitted from the selected-execution capture and require separate application
accounting. No cross-dispatch LDS candidate is formed.

The runtime neither compiles nor diagnoses races. Its transport completion does
not synchronize guest LDS accesses.

In either mode, applications must check completion values and finish status.
The plugin tracks signals successfully created through the hooked
`hsa_signal_create` or, when provided by the runtime, `hsa_amd_signal_create`
after plugin installation. Signals created before installation, imported from
another process, or obtained through other APIs or by bypassing the hooks are
untracked. They cannot be used as nonzero dispatch completions and receive no
failure notification.

In controlled mode, every dispatch completion must be a fresh, dedicated tracked
signal initialized to `1`. In application mode, the original dispatch completion
may be null. On a qualified ROCr runtime with tracked completions explicitly
enabled, a tracked signal may have one pending dispatch owner. The adapter
observes a private completion and publishes the corresponding update to the
tracked signal. The [multi-entry runner](../tests/patch/consan/consan_multi_entry_runner.cpp)
uses null dispatch completions and waits for its tracked following-barrier signal;
that remains a supported application pattern.

When the plugin rejects a dispatch before submission, it records failure and
stores `-1` to its tracked application completion signal, unless pending work
already owns that signal. Rejected batches also notify tracked AND/OR barrier
completions with `-1`, preserving signals owned by pending dispatches. Once the
runtime has failed, it discards later AND/OR barriers with the same notification
rules. Healthy barriers retain their original packets and may follow a
completion gate in the application profile. Unrecognized packet types are discarded without completion notification, even if
their signals are tracked. Clients must use bounded waits: a discarded barrier with an
untracked signal can retain its initial value, and a dependency requiring `0`
is not satisfied by the failure value `-1`.

A successful individual dispatch can leave a counter positive, for example
after a decrement from `2` to `1`. A positive count means the final wait is
still pending. At the final wait for a value less than `1`, require exactly
`0` before reading kernel output. The rejection notification `-1` can release
that wait, and both `-1` and a timeout indicate failure. The
[example runner](../tests/patch/consan/consan_hsa_runner.cpp) enforces this check.

Keep resources alive until their ownership handoffs have drained. The controlled
runner uses a successful `rj_consan_drain()` before releasing each completed
dispatch's signal. Call `rj_consan_finish()` while HSA and the remaining dispatch
resources are still alive, and check for return `0` before tearing them down or
calling `hsa_shut_down`. A nonzero finish status means the capture was not saved
successfully, even if earlier kernels completed normally. In controlled mode the
plugin refuses HSA shutdown until finish reaches its terminal state. The
application must retain the finish status to determine capture success. A failed
finish does not promise recovery from work still in flight.
Unexpected C++ exceptions terminate the process and do not promise recovery,
cleanup or completion of outstanding work.

#### Application infrastructure profile

`RJ_CONSAN_APPLICATION_PROFILE=1` enables the bounded application adapter.
`RJ_CONSAN_NATIVE_IMAGES` is a colon-separated list of exact original code-object
files whose entries remain native and uncovered. The runtime verifies their
complete ELF/metadata inventory and matches both bytes and digest before loading
them. These images do not require a prepared artifact. An optional selected
artifact still requires `RJ_CONSAN_ARTIFACT_DIR` and
`RJ_CONSAN_SELECTION_PROFILE`, together with `RJ_CONSAN_CAPTURE_PATH` for its
capture. Native-only execution does not require a capture path; native execution
cannot substitute for a selected artifact's capture.

When ROCclr opens a code object through the AMD loader's file-region reader,
ConSan copies the requested bytes so ROCclr can close the descriptor before
executable load. Even for an unchanged native image, ConSan passes those bytes
to ROCr through a memory reader. The resulting `memory://` URI omits the
original file path and file offset. HIP's device sanitizer relies on a
`file://` URI to reopen the code object, so its reports may lack symbols for
these loads.

This adapter imposes no additional limit on the number of live system-memory
compute queues; queue creation remains subject to ROCR and system resources.
For HIP, set `DEBUG_CLR_AQL_DEV_QUEUE=0` and `DEBUG_CLR_DEV_SIGNALS=0` before
HIP initializes. These select system-memory AQL rings and individually created
host signals for HIP streams. On systems with a device signal pool and no
attached profiler, CLR can otherwise allocate stream signals through
`hsa_amd_signal_batch_create` even with a system-memory ring. Pooled segmented
HIP graphs can still allocate host signals through that batch API with both
flags set. Batch signals bypass the individual create hooks. A graph segment
that uses such a signal as a kernel dispatch completion is rejected as untracked.
Device pools without host atomics also cannot support the observer's host update.
Queues created through `hsa_amd_queue_create` before image loading are supported.
Queue priority and CU mask are retained. Freeze resolves every entry before
publishing bindings, and kernel objects must be distinct across the admitted
modules. Native ABI checks permit compiler hidden arguments, constant pointers,
nonzero private segments, and descriptor register allocations larger than their
metadata requirement.
Selected-entry qualification retains its stricter register and ISA requirements.

For a standalone native image, the adapter checks the ELF mappings and
validates the AMDHSA note one kernel at a time, including arguments of kernels
that never launch. It retains the dispatch ABI and original bytes. The
65,536-node budget applies separately to the retained root and each kernel.
The MessagePack depth and container limits still apply. At freeze,
`hsa_executable_iterate_agent_symbols` supplies the kernel handles for the
agent. Every kernel must match one unique descriptor and its ABI. A missing,
duplicate or unexpected kernel prevents publication of the entire module.

Preparation and artifact verification still use the complete metadata
document with limits of 1,024 entries and 65,536 nodes per image. A native
sibling of a selected entry follows the same artifact checks and symbol
lookup as the selected entry.

The application packet profile accepts standard dispatches and AMD extended
format 3 dispatches. Dispatches use null completion by default. Set
`RJ_CONSAN_APPLICATION_TRACKED_COMPLETIONS=1` only with a ROCr runtime validated
to drain expanded intercept callbacks at full wrapped-ring capacity without a
new application doorbell. ROCr exposes no capability for this retry guarantee.
With the opt-in, the completion handle must be tracked through the installed
core/AMD signal-create hooks. An idle tracked signal on a rejected dispatch
receives the failure value `-1`.

The adapter prepares each ROCr callback in packet order, up to the shared
1024-execution budget. By default it writes each accepted packet separately so a
full callback can drain on runtimes with limited overflow retry. With tracked
completions enabled it writes the admitted prefix in one call to keep later
packets from overtaking a buffered gate. Hardware workgroup limits and required
workgroup shapes are checked; the metadata flat bound is
retained as inventory rather than imposing the selected detector's launch bound
on native packets. The completion field changes to a fresh runtime-owned
signal. Native packet header fences, dependency signal, arguments, resources,
cluster geometry and performance hints are preserved. Extended format 4 remains
unsupported.

Multiple launches may remain pending. Each tracked nonzero completion signal
may belong to one pending dispatch. After observing exactly zero on the private
signal, the observer copies the proxy's dispatch timestamps to the original
host signal, updates its value with release ordering, and releases its lease.
The update subtracts one for a counter and stores zero with
`AMD_SIGNAL_HINT_VALUE_BINARY`. The adapter uses the plain handle for host
operations and preserves supported packet timestamp hints on the proxy.
`AMD_SIGNAL_HINT_INTR_NONE` and `AMD_SIGNAL_HINT_INTR_ON_ZERO` require an
eventless signal, since ROCr host operations can notify the event on every
update. HIP can use `DEBUG_CLR_SIGNAL_HINTS=0` to select default completion
modes. A signal can be reset and reused after forwarding. Destroying a pending
signal or sharing it across pending dispatches rejects. Selected arguments and report storage remain owned through the
independent snapshot.

A packet with the barrier bit set must follow the forwarded completions of
earlier work on its queue. If any such completion is outstanding at
submission, the adapter puts a barrier-AND packet ahead of the original
packet. The observer releases its private dependency after it forwards that
queue's earlier counters. This preserves the completion order even if the
observer runs late and leaves independent queues free to progress. Private
gates remain allocated through queue destruction. Proxy publication and gates
can affect timing. Queue and executable destruction wait for their own
launches. Drain waits for the submitted prefix even if a later launch completes
first.
Coalesced batches apply the execution budget to dispatches individually, so a
trailing barrier does not consume an execution slot. If a dispatch exceeds that
budget, following tracked barrier completions receive failure notification while
pending dispatch ownership is retained.

Native-only finish drains and joins the observer without creating a selected
capture. Success means native infrastructure completion, with no ConSan probe or
LDS-analysis coverage. A configured selected artifact that never starts capture
fails finish. In application mode, shutdown automatically finishes before releasing
the final tracked HSA reference. An intermediate `hsa_shut_down` leaves admission
open for clients that still hold a reference. Tracking starts with the installing
`hsa_init` reference and counts successful initialization and shutdown calls
through the installed API table; cached calls that bypass its hooks are outside
this contract. Explicit finish remains available for retaining its status.
An application must treat tool-install failure as failure: ROCR may continue
running the original program after rejecting a tool.

Runtime ownership ends at `OnUnload`, rather than at C++ static destruction, so
earlier-registered HIP exit handlers can still destroy executables through the
hooks. Deletion is deferred through an enclosing shutdown call. Both Linux plugin
variants use `NODELETE` to keep hook code mapped when ROCR closes the tool inside
that call; Runtime resources are still released, but the DSO mapping remains for
the process lifetime.

#### LDS capture in applications

The application adapter accepts qualified LDS artifacts as well as execution
trace artifacts. The analysis scope describes the GPU observations; the
execution mode separately records how the runtime completes and captures them.
Application LDS captures therefore record system-visible completion without
claiming application-signal forwarding, a single queue, nonoverlap, or disabled
profiling. Optional tracked completion forwarding is handled by the adapter;
the capture retains application-mode completion/visibility evidence.

LDS qualification and launch limits remain in force. Each selected dispatch
requires complete one-dimensional workgroups, at most sixteen workgroups,
supported kernargs, and enough runtime-owned report storage. Extended-format-3
selected dispatches require unit cluster sizes. Rejected geometry or allocation
failure does not submit a partially bound dispatch or publish a successful
capture.

The observer owns each completed report snapshot before report storage can be
reused. Pending executions retain independent reports and copied arguments;
the collector preserves submission order even when completion arrives out of
order. LDS diagnosis remains local to each execution and workgroup. These host
transport mechanisms do not add guest LDS synchronization.

`ConSanMultiEntrySim.ApplicationLds` and `.ApplicationLdsBarrier` execute the
original A/B/C/A fixture and its numerical oracle through this application
adapter, then analyze a closed LDS capture again without its original and
prepared input paths. They exercise simulated GPU probes and establish no
physical-GPU coverage.

#### Execution trace for application transport

Use an explicit profile to instrument entry and terminal boundaries without
performing LDS analysis:

```bash
"$consan_prepare" original.hsaco gfx1250 new-artifact-directory \
  --profile execution-trace --entry kernel_a --entry kernel_b
export RJ_CONSAN_APPLICATION_PROFILE=1
export RJ_CONSAN_ARTIFACT_DIR=/absolute/path/to/new-artifact-directory
export RJ_CONSAN_SELECTION_PROFILE=<printed-selection-profile>
export RJ_CONSAN_NATIVE_IMAGES=/absolute/path/to/exact-runtime-helper.hsaco
```

Keep the selected original image out of `RJ_CONSAN_NATIVE_IMAGES`: exact native
matches deliberately remain native. The new profile has a distinct options and
selection digest. Existing artifacts/captures must be regenerated after a producer
contract change; runtime and offline decoding reject mismatched contracts.
Execution tracing rejects LDS-only options, including `--flat-policy`,
`--address-groups-per-site`, and the sampling controls.

This profile admits the explicitly qualified target/wave combinations below.
Selected entries require zero private segment, a closed CFG, recognizable
terminal instructions, an enabled original workgroup-X input, and the shared SBI
preservation/resource checks. Natural loops and zero LDS are supported. Unqualified
calls, indirect control flow, guest PC introspection and VGPR deallocation remain
outside this profile. Entry/exit boundary mappings are separate from LDS access sites; a
trace manifest has no LDS sites.

The target capabilities admit gfx942/gfx950 wave64, gfx1100/gfx1201 wave32 or
wave64, and gfx1250 wave32. Each uses its own compiled probe image and native
workgroup-X entry input: an SGPR on gfx942/gfx950/gfx1100, TTMP9 on gfx1201/gfx1250.
`ConSanTargetApplicationSim.<target>.wave<wave>` executes original and instrumented
workgroup output oracles, validates every entry/exit row including a partial last
wave, and analyzes the closed capture again without original/prepared paths.
The same original baseline also checks application LDS captures for each listed
mode, requiring nonempty observations and independent replay. These tests
establish simulator coverage for the listed capabilities, not
physical-device qualification. Unknown targets and unsupported wave modes remain
rejected.

Trace preparation rejects MFMA/SMFMAC producers until callable register spacing
is proven, including CDNA3/4 forms using only ordinary VGPR operands. Best-effort
preparation retains those kernels natively with an owning skip reason.

CDNA5 uses the shared bounded callable policy for dense F16 WMMA and decoded
TRANS producers. Execution tracing also admits the exact non-XDL
`v_wmma_f32_16x16x4_f32` form at kernel boundaries. The original WMMA instructions
and operand-reuse flags remain unchanged, and no callback splits their sequence.
The shared policy rejects interior callbacks in code objects containing this
FP32 form; it does not claim preservation of hidden operand-cache state across
such callbacks. Other matrix families and packed-permute adjacency produce a
typed unsupported-instruction reason. The shared DBI check remains object-wide,
so an unsupported unselected sibling can conservatively leave selected entries
native too. Invalid callbacks, ABI or preservation plans remain hard errors.
Entry-prologue and callback branches that exceed a representable branch range
use the same typed capacity fallback as other trampolines; malformed coordinates
remain hard errors. `--require-all` rejects either coverage gap before publication.

For gfx1250 wave32, a bounded computed-flow path admits
local get-PC literal chains and finite leaf-call targets. The original chains
and call bodies retain their instruction locations; every target must remain
in the same entry's scope, and every acyclic, nonnested callee path must return
through its unmodified hardware link. This path permits boundary instrumentation
only and still requires proven zero VGPR banks at callback locations.
Unresolved or cross-entry transfers, nested or recursive calls, code-address or
saved-link observations as data, and VGPR deallocation remain outside the profile.

Selected dispatches require complete 1D workgroups, up to 512 groups, and retain
the original required workgroup shape and metadata flat bound. Extended-format-3
selected packets require unit cluster sizes in every dimension: TTMP9 supplies
a cluster coordinate for nonunit clusters and cannot identify a unique report
row. Native dispatches retain support for nonunit clusters. A GPU probe uses
snapshots of original VGPR0 lane zero and the target's workgroup-X input to
identify local wave and workgroup. Every expected row must contain its own serial,
entry, flattened row, workgroup, local wave and exactly one entry plus one exit
observation. The host initializes these counters to zero; it does not synthesize
probe execution.

Application trace accepts original kernargs only when pointer-info proves a
known HSA allocation, a nonnull equal host/agent base, and the full argument
extent. CPU-mapped coarse allocations are allowed for this pre-publication copy;
unknown, locked, inaccessible or aliased pointers are rejected. The runtime-owned
wrapper, context and report still use a fine-grained CPU pool. Original arguments
and the original guest pointer are saved before forwarding the dispatch, so
completion never requires rereading application-owned kernargs.

Selected packets retain their representation, dependency signal, cluster
geometry, performance hints and barrier bit. They replace kernargs/completion and
strengthen acquire/release fences to SYSTEM for report visibility. The application
adapter accepts a null completion or, when enabled on a qualified runtime,
forwards the completion to a tracked signal. After private completion becomes
visible, the observer subtracts one from a counter or stores zero to a binary
signal, both with release ordering. Packets with the barrier bit set
follow earlier forwarded completions on the same queue, as in the native
application path. Saved completion evidence certifies private completion and
visibility. It carries no single-queue or nonoverlap guarantee.

The observer copies each completed report into independent owning host bytes
before permitting storage reuse. A serial-keyed queue lets observation and copy
continue while the writer emits captures in submission order. Application report
slots are bounded by the execution and cumulative capture-byte budgets; legacy
LDS admission retains its 16-slot limit. Queue/executable teardown waits through
its launches' independent copy, and finish waits for the submitted prefix and
successful End/close/publication.

`rj_consan_analyze` dispatches trace captures to a separate transport analyzer.
Its JSON says `scope: execution_trace` and `lds_analysis: not_performed`, with
expected/completed rows, validated entry/exit event counts, per-execution gaps and
native-uncovered entries. It emits no LDS verdict or race counters. A successfully
written trace report returns exit 0, including reports with transport gaps.
`--require-complete` returns 1 for incomplete observed transport;
`--fail-on-findings` does not turn transport gaps into LDS findings. Invalid input
returns 2 and output failure returns 3. `--examples` remains an LDS-only option and
does not change trace diagnostics. An empty execution list cannot certify transport.

Registered `ConSanExecutionTraceSim.Groups1`, `.Groups16` and `.Groups512` controls
execute the original whole A/B/C/A fixture with original CPU output oracles and
native mixing, then replay in a fresh process after removing test artifacts.
Their application's following completion barrier is part of the fixture; the
ConSan interceptor adds none. These controls exercise simulator execution,
including TTMP workgroup attribution, and do not establish physical-GPU coverage.
`ConSanExecutionTraceSim.Preload` runs the same path with a gfx1250 entry that
reads its last preloaded dword from `s27` after the entry callback. It compares the
original and traced outputs and checks the trace rows.

### Execution evidence and analysis scope

The capture producer declares its actual execution mode independently of the
selected analysis scope. Controlled execution records the enforced single-queue,
nonoverlap, profiling-disabled and system fine-grained conditions. It also records
completion, visibility and successful forwarding to the original application
signal. Application execution records system fine-grained transport and private
completion visibility. When tracked completions are enabled, the adapter
publishes the release update to the tracked signal. The capture evidence records private
completion visibility for either application completion form. Both modes
require an independent owning snapshot before report storage can be reused.

Readers accept only these two complete execution-condition combinations. Every
execution's completion evidence must match its containing header: changing a
header cannot relabel forwarded evidence as private visibility or the reverse.
The LDS and execution-trace analyzers select their checks from the saved scope;
queue restrictions and host signal forwarding do not establish guest LDS
ordering. LDS barrier ordering still requires the GPU barrier observations.

The application adapter admits selected entries with qualified LDS or execution
trace facts. The shared capture codecs and analyzers validate the declared
execution conditions and apply the checks for the saved analysis scope.

The producer contract changed with this interpretation. Regenerate prepared
artifacts and captures together; older producer contracts are rejected rather
than guessed or silently upgraded.

### Offline diagnosis

The analyzer validates the closed capture, joins GPU observations to static
instruction facts, runs the checks, and emits JSON findings and coverage. The
capture owns the evidence needed for replay; analysis needs neither the
original code-object files nor live HSA state.

Each selected entry retains its qualified scope. A native entry can carry an
LDS absence certificate in its image facts. Selected LDS entries may use
different no-synchronization, barrier, and barrier-loop scopes in one image.
Mixing selected LDS and execution trace scopes is rejected before publication.
The shared contract retains LDS scopes 1 (no synchronization), 2 (workgroup
barrier), and 3 (bounded barrier loop), with execution trace assigned scope 4
and device publication assigned scope 5.
Readers interpret each scope's row fields independently. Trace counters do not
record barrier completions.

## Available analysis

`LdsRaceDetection` is the only implemented analysis. It checks ordinary native LDS
reads/writes, admitted Group-FLAT loads/stores, and admitted relaxed LDS atomics
at naturally aligned addresses. It uses the same observations for two checks.
All supported targets admit ordinary single-range b8, b16, b32, b64, b96, and
b128 native LDS operations on gfx942/gfx950 wave64, gfx1100/gfx1201 wave32 or
wave64, and gfx1250 wave32.

| Check | What it reports |
| --- | --- |
| Cross-wave conflict | Address-group records from different waves access overlapping half-open byte ranges, with at least one ordinary write or an ordinary read paired with an atomic. Atomic/atomic and read/read pairs are excluded. |
| Same-instruction ordinary-store collision | Multiple lanes of one store observation write the same LDS range. |

### Analysis and admission

Preparation accepts a limited instruction/access subset with no synchronization,
or qualified full-workgroup barriers on the supported target/wave profiles.
On every supported target and wave size, relaxed native `ds_add_u32` and
`ds_add_f32` record four-byte Atomic accesses. `ds_add_u64` records eight bytes.
The native `ds_add_f64` also records eight bytes on gfx942, gfx950 and gfx1250.
The gfx1100 and gfx1201 instruction sets have no native FP64 LDS atomic add.
Returning `ds_cmpst_rtn_b32` / `ds_cmpstore_rtn_b32` contributes one four-byte
Atomic access on both compare outcomes and preserves the guest destination.
If the comparison succeeds, the instruction writes the replacement value; if it
fails, LDS remains unchanged. Either outcome can produce a conflict report with
an unordered ordinary load of the same bytes from another wave.
The probe captures the effective address and guest EXEC before the original RMW.
The report alone therefore cannot tell whether a compare-store exchange succeeded.
This observation contributes no ordering edge. Other atomic and barrier forms
require their own qualification. Exact
conditions are defined by [compiler qualification](../lib/rocjitsu/src/rocjitsu/code/patch/consan/lds_race.cpp)
and [runtime admission](../lib/rocjitsu/src/rocjitsu/hooks/consan/hsa_plugin.cpp).

The device-publication profile supports gfx942 and gfx950 wave64, gfx1100 and
gfx1201 wave32 and wave64, and gfx1250 wave32. It admits one returning global U32 add
of one at device scope in the entry block, within the original release,
return-ready wait and acquire invalidate sequence. The gfx1250 release uses
device writeback and an LDS drain. The gfx1201 release uses a store wait and
a combined load/LDS drain. The gfx942 and gfx950 release uses device writeback
and a combined VM/LDS drain. A single workgroup of two full waves runs in one
dispatch. Preparation
requires the metadata's maximum workgroup size to permit that group, with the
required shape either absent or `[64, 1, 1]` on wave32 and `[128, 1, 1]` on
wave64. This profile records native LDS accesses. Each wave must execute the
atomic with only lane 0 active (`EXEC_LO == 1` and, on wave64, `EXEC_HI == 0`).
Preparation can admit other masks. Replay uses the mask recorded by the probe
to reject outcomes with other active lanes.

Each wave has one outcome slot independent of LDS sampling. Replay reports
the lane-zero address and old value copied by the probe, the wave-local
sequence, and possible global store sites. Preparation rejects a gfx1201
entry if an earlier memory result can still write either address word or the
return VGPR when the atomic issues. An original wait before issue can
establish readiness, including a wait after the addend move. On gfx1250,
the report marks the saved values unusable for ordering when that check
fails. Replay reports `new: null` when the saved values are unusable or the
addend is unproven. It also checks that
retained pre-atomic accesses have sequence numbers at or below the saved
boundary and that post-atomic accesses have higher sequence numbers. A
contradiction invalidates that wave's outcome. Use `--sampling-preset=max`
to record the LDS accesses.
The default preset skips workgroup 0 on dispatch serial 1, so a default
capture of this profile can show both counter transitions and no LDS pair.

For a lane-zero write and peer lane-zero read, replay checks their
original program order and observed sequences against the two returning
operations. An aligned four-byte token with unique transitions 0→1 and 1→2
can order the pair when every possible modifier is accounted for and the
original addend move is safe from outstanding memory results and overlapping
gfx1250 WMMA operands. An earlier load that could overwrite the addend needs
a completion wait in the original code before the move. Preparation rejects a
gfx1201 entry if it cannot prove the addend. For the admitted gfx1250 F16 WMMA,
preparation credits four adjacent canonical `v_nop` instructions after the
WMMA as proof of spacing for an overlapping move. On gfx1250, preparation
allows capture with an unproven addend and replay leaves the dependent pair
unresolved.

On gfx942 and gfx950, preparation rejects any earlier load or atomic that can
write the scalar base, vector offset or addend, even if a guest wait drained
its result. The fixture loads the token pointer into `s[4:5]`, waits with
`s_waitcnt lgkmcnt(0)`, then uses `s_mov_b64` to copy the pointer into the fresh
atomic base `s[30:31]`. Using either pair directly as both the load destination
and the atomic base fails this check.

An acquire-only gfx1250 control replaces the three-dword device writeback
and one-dword LDS drain with four NOPs. Its load, store and XNACK waits remain
in place. On gfx1201 the acquire-only control replaces the combined load/LDS
drain with a NOP.
On gfx1100 an original `s_waitcnt` with a zero LGKM limit completes the
kernarg pointer loads used to bound the output stores. The same wait can
also drain other counters. The returning `global_atomic_add_u32 ... glc`
overwrites a literal zero vector offset and leaves the scalar address intact.
Two e32 moves establish
the zero offset and addend one. The original release waits for VS and LGKM. The
acquire-only control replaces the LGKM drain with a NOP and keeps the VS wait,
the VM return-ready wait and both cache invalidations (`buffer_gl1_inv` then
`buffer_gl0_inv`). An earlier load or returning atomic into the address pair or
either vector operand prevents qualification. The acquire-only form also requires
that no earlier guest LGKM wait could have completed a preceding LDS writer.
On gfx942 and gfx950 the returning `global_atomic_add ... sc0` overwrites its zero vector offset.
The probe takes the token address from the unchanged scalar base after `s_waitcnt vmcnt(0)`.
The acquire-only control removes both `buffer_wbl2 sc1` and the combined VM/LDS
wait. It retains the return-ready wait and `buffer_inv sc1`.
With complete evidence the overlapping pair remains a confirmed conflict
when no earlier guest wait could have drained the LDS write. An earlier
standalone or combined DS wait can participate in a workgroup release with
the retained waits. In that case, replay leaves a dependent same-token pair
unresolved. Replay applies the same rule to older captures whose weakened
profile did not check for earlier waits.
A second control uses two distinct four-byte tokens initialized to 0 and 1.
It reaches the same consumer branch and retains the peer conflict.

For this profile, preparation can bound B32 global stores whose scalar base
is an ordinary SGPR pair from a completed B64 load of a naturally aligned kernarg
pointer slot. On gfx1201, any wait with a decoded KM threshold of zero proves
completion of these loads, including the compatibility `s_waitcnt 0`.
The vector byte offset is either zero or the initial workitem X shifted right
by three (wave32) or four (wave64) under lane-zero EXEC. Both halves of wave64
EXEC must identify lane zero alone.
Replay checks the aggregate byte range against both observed token addresses
using the saved pointer argument. An unknown or overlapping range leaves
the affected cross-phase pair unresolved. Checked nonzero bounds cover at
least the four-byte store width. Older captures and dispatches using an older
prepared artifact still report the saved values and possible stores, with no
cross-phase ordering proof when the newer operand checks are absent.

The controlled caller can set
`RJ_CONSAN_PUBLICATION_ISOLATION=exclusive-unaliased-dispatch` before
dispatch only when it owns the storage and guarantees that the original
pointer arguments and their address bindings stay immutable, allocations
have no alias mappings, and no CPU, other kernel, DMA or foreign agent
modifies guest memory during execution. The runtime saves this assertion
with the dispatch. Its default is unknown. Older captures, missing outcomes,
uncovered lanes and absent isolation leave dependent pairs unresolved.
Independent same-side conflicts and instruction collisions retain their
usual verdicts.

Entries in one image must have disjoint, closed scopes and the same target/wave
mode. Shared code, cross-entry control flow, calls and unknown ownership reject
preparation. Each selected entry has its own original ABI, bootstrap, resources
and static site mapping. Unselected native siblings remain in the whole image;
this does not provide arbitrary native queue or HIP application integration.
The multi-entry simulator fixture qualifies gfx1250 wave32; single-entry coverage
on other modes does not establish their multi-entry execution qualification.

The subword forms are byte/halfword stores and whole-register signed or
unsigned byte/halfword loads. D16 loads place a zero- or sign-extended byte
(`ds_load_u8_d16`, `ds_load_i8_d16`) or a halfword (`ds_load_u16_d16`) in
the low half of a VGPR. Their `_hi` variants select the high half. In active
lanes the unselected half is preserved on gfx1100/gfx1201 and cleared on the
SRAM-ECC gfx942/gfx950/gfx1250 profiles. Inactive lanes keep the entire VGPR.
`ds_store_b8_d16_hi` and `ds_store_b16_d16_hi` store bits 23:16 or 31:16
of the source VGPR, respectively. The LDS range is one byte for byte forms
and two bytes for halfword forms.

The wider forms are
`ds_store_b32/b64/b96/b128` or `ds_load_b32/b64/b96/b128` on gfx1100/gfx1201/gfx1250.
gfx942/gfx950 use the corresponding `ds_write_*` and `ds_read_*` names.
Access probes capture addresses before an aliased load can overwrite them, record actual byte
widths and byte immediates, and preserve every guest result word. For b96 the
range spans three dwords. Its effective start must be 16-byte aligned so the
range is independent of the launch alignment mode. The minimum fixed LDS extent is four bytes.

On all seven supported target/wave profiles, Group-FLAT B32 loads and stores
record four-byte LDS ranges. Unsigned and signed halfword loads, D16 low/high
loads, and low/high halfword stores record two bytes. B64 and B128 loads and
stores accept two- and four-word data tuples, respectively. They record a single
eight- or sixteen-byte range. A native access that overlaps any part of the tuple
can produce a finding. The saved site identifies the Group-FLAT origin and its
byte width.

Preparation follows the shared-aperture high word through register copies
into the address VGPR pair. A site is exact when the shared high word is proven
on every incoming path for every active lane. The probe samples the low word
before the access, including when a load overwrites an address register, and
adds the byte displacement. gfx942, gfx950, and gfx1100 use 8-byte instructions.
gfx1201 and gfx1250 use 12-byte VFLAT instructions with a signed displacement.

The default policy also admits a scalar pointer-high select between a known
shared high word and either an unknown SGPR or the inline zero used in a
null-pointer check. Its range and findings are conditional on the shared high
word being selected. The guest executes the original instruction on either
branch. If the other arm selects a valid global address, its sampled low word
can fall outside the LDS allocation. Replay then reports
`invalid_or_out_of_bounds_effective_range` and marks coverage incomplete.

The default policy also recognizes two local hip-moi specializations,
`hip_moi::context::lds_load_at<unsigned>` and `lds_store_at<unsigned>`.
A single kernel calls a uniquely named, sized ELF function with one direct call.
The straight-line body must preserve the call's return SGPR pair and return to the
caller's continuation. The matching four-byte read or write must be the body's
last memory operation. Its condition is the API contract that the pointer
belongs to this workgroup's LDS. Known non-group address facts take precedence.
The saved site retains the calling kernel as its owner and identifies the helper
premise at the original instruction PC. Other specializations, ambiguous
function symbols and additional calls have no helper-contract qualification.

The original PCs of observed LDS accesses and workgroup barrier completions
must increase along the executed path through the caller and helper. Replay
uses those PCs to assign each access to its barrier phase. For example, a
helper load that executes before a caller barrier must have a lower PC than
the barrier completion. A helper store that executes before a caller LDS read
must likewise have a lower PC than that read.

Append `--flat-policy=strict` to the prepare command to admit only proven
Group-FLAT sites. A **FLAT exclusion** keeps a FLAT instruction in the guest
program while omitting it from the LDS observation set during qualification.
This lets ConSan observe other eligible accesses in the same entry. The
analyzer reports the original offset and the reason in `flat_exclusions`.

| Reason | Why qualification excluded the site | Effect on LDS coverage |
| --- | --- | --- |
| `non_group` | The address is known to be outside LDS, for example global or private memory. | No reduction from this site. |
| `unresolved` | The address could be in LDS, but neither policy can classify it as an LDS access. | Incomplete. |
| `strict_excludes_likely` | The default `likely` policy would admit the site under a saved premise, but `strict` requires proof. | Incomplete. |

Two-address native LDS loads and stores support 32- and 64-bit elements,
including stride-64 variants (`ds_read2`/`ds_write2` on gfx942/gfx950 and
`ds_load_2addr`/`ds_store_2addr` on gfx1100/gfx1201/gfx1250).
One guest instruction produces one occurrence and shares the configured
base-address group quota across both elements. The default is four groups.
Each group records the pre-instruction base and lane mask. Saved site facts
retain both encoded offsets in operand order. Replay adds each offset times
the element size to the recorded base, with an additional factor of 64 for
stride-64 forms. For example, a b32 operation with offsets 3 and 5 covers
bytes [base + 12, base + 16) and
[base + 20, base + 24). With equal offsets, gfx942/gfx950 coalesce the access;
a store uses DATA0. Two read destinations do not imply two physical requests.

The following matrix transpose reads gather LDS data from physical source lanes
and distribute the result across destination lanes. Each source lane contributes
one contiguous range starting at its pre-instruction address VGPR plus the byte
immediate. Only the returned elements undergo the matrix permutation. The
before-instruction probe also covers an address VGPR aliased by the destination.

| Element bits | gfx950, wave64 | gfx1250, wave32 |
| --- | --- | --- |
| 4 | `ds_read_b64_tr_b4` (8 bytes) | `ds_load_tr4_b64` (8 bytes) |
| 6 | `ds_read_b96_tr_b6` (12 bytes) | `ds_load_tr6_b96` (12 bytes) |
| 8 | `ds_read_b64_tr_b8` (8 bytes) | `ds_load_tr8_b64` (8 bytes) |
| 16 | `ds_read_b64_tr_b16` (8 bytes) | `ds_load_tr16_b128` (16 bytes) |

On gfx950, a defined active transpose requires full EXEC and the B64
destination starts at an even VGPR. The simulator issues no requests at
empty EXEC. Replay rejects a nonempty partial EXEC and reports
`partial_exec_lds_transpose`. The capture profile conservatively requires a
16-byte-aligned effective start for packed B96. [CDNA4 ISA, section 11.4](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf)

On gfx1250, all 32 physical source lanes request data even at partial or empty
EXEC and in a short final wave. Each transpose record preserves the guest
EXEC separately from the source lanes which actually requested the recorded
range. Finding examples expose `mask_role` as `transpose_source_lanes` and
`anchor_exec` as the original mask. Physical source lanes may exceed the
number of logical workitems in the last wave. Transpose reads use the same
configured address-group quota as ordinary operations, with a default of four.
On gfx1250, the `cell_transpose_loss` test selects 16 distinct address groups
per site. `--address-groups-per-site=16` retains all of them without quota
exhaustion. [CDNA5 ISA, section 11.2.4](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna5-instruction-set-architecture.pdf)

Access widths are measured in bytes. For a fixed-width site, the producer sets
`NativeLdsAccess::width` and `SiteFacts::width` to the decoded width of 1, 2,
4, 8, 12, or 16 bytes. A committed record must match that site width.
Both tensor DMA directions use zero in both static fields to indicate that the descriptor
supplies the width at issue. Each committed tensor record carries the sampled
element's width of 1, 2, 4, or 8 bytes. A committed record with width zero is
invalid for every site. An all-zero uncommitted report slot represents vacant
storage.

A dual-address instruction still owns one physical site and one dynamic access
sequence. Its probe captures the original base and active lane mask once before
the guest load can overwrite its address register. Static facts retain both
8-bit element indices and the ordinary or stride-64 scale. The analyzer expands
the retained base into two separate ranges and renders their `range_id` as 0 or
1. For b64 indices 3 and 5, the ranges are `[base+24, base+32)` and
`[base+40, base+48)`; the bytes between them are not accessed. Each range is
bounds-checked with wide arithmetic, independently of the other range.

Different lane bases can make opposite ordinals of the same store collide.
Those findings retain both lane masks and range ordinals. Coincident element
indices follow the concrete target's request semantics: targets that ignore the
second coincident request retain only ordinal 0. Both ordinals share the same
base-group reservation and loss evidence under the configured quota. Single-range
static facts retain their zero recipe word and wire representation. Older readers
reject nonzero dual recipes.

Range admission checks bounds by subtraction before calculating ends. Diagnosis
sweeps checked ranges, retaining grouped counts for identical ranges, excluding
Read/Read and same-wave pairs, and treating adjacent ranges as disjoint. Natural
alignment and the admitted widths bound active range shapes. Widths share the
same per-site address-group quota, loss rules, exact collision masks, and qualified
barrier certificates. The compatibility token/options reject older b32-only
producer interpretations and target-specific width restrictions.

### Workgroups and synchronization

LDS belongs to a workgroup. Observations are kept separate by run, dispatch,
workgroup and wave, so equal LDS offsets in different workgroups cannot form
conflicts. Each workgroup's synchronization evidence is also independent.
All supported target/wave profiles admit up to sixteen complete 1D workgroups,
including partial final waves. Multi-group launches require the original
kernel's workgroup-X input, which entry snapshots preserve before guest
instructions can overwrite it.

Barrier qualification recognizes an original LDS drain followed by a
full-workgroup barrier: `s_barrier` on gfx942/gfx950/gfx1100, or a matching
signal/wait pair on gfx1201/gfx1250. It requires at least two waves per workgroup.
Original CFG dataflow must prove no outstanding LDS at each barrier signal.
Native LDS accesses and admitted FLAT instructions set the pending state.
An original zero LDS wait clears it. Predecessors join with OR, including loop
backedges and local helper calls and returns, so all incoming paths must clear
their pending LDS accesses. Facts distinguish an adjacent zero wait from a
`NoOutstandingLds` proof; the latter stores zero in the unused drain offset.
Legacy waits need a zero LGKM threshold. Split-barrier drains may use
`s_wait_dscnt` or a combined load/DS or store/DS wait with a zero DS threshold;
the additional load/store threshold may be nonzero. Intervening instructions
are allowed before the signal if they introduce no later LDS. Signal and wait
still share one block without intervening memory or barrier operations. Probe
envelope drains never participate in this proof.

In acyclic flow, every path to an exit must pass through each barrier group.
A barrier loop may instead use one basic block with a conditional self-backedge
and a forward exit, with all barrier groups inside that block. A preheader may
bypass the loop for zero iterations. These restrictions give every completed
iteration the same static barrier order without assuming uniform trip counts.

On gfx942 and gfx950 wave64, `buffer_load_dword` with `offen lds` records a
4-byte Write for each retained active physical lane. Gfx950 also admits
`buffer_load_dwordx4` for a 16-byte Write. [MI300 ISA, §9.1.9](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-mi300-cdna3-instruction-set-architecture.pdf#page=80)

Both forms require `offen lds` with `idxen` clear, a zero instruction offset,
and inline `0` for `soffset`. The vector offset register and all four resource
descriptor registers must be within the kernel's VGPR and SGPR allocations,
respectively. The `sc0`, `sc1`, and `nt` modifiers must be clear. In particular,
preparation rejects `buffer_load_dword` with `offen sc0 sc1 lds` on gfx942.

Preparation requires a same-block `s_mov_b32 m0, constant`
followed only by one or more `s_nop` instructions before the transfer. The
NOPs provide the M0-to-LDS-DMA wait state. The LDS base uses M0 bits 15:0
on gfx942 and bits 17:0 on gfx950. The base must be width-aligned, and the
fixed group allocation must cover all 64 lanes at that base, even when the
runtime EXEC is sparse. The recorder computes `base + lane * width` before
cell selection. A zero EXEC produces no range. The original issuing block
must drain VM to zero before other memory, synchronization or control flow.
Disjoint transfers may share a drain. The saved site facts identify the original
VM drain PC. Cross-wave ordering still requires a qualified workgroup barrier
and the peer completion records.

On gfx1250 wave32, the B8, B32, B64 and B128 async global transfers
with a zero encoded offset record one LDS range per active lane.
`global_load_async_to_lds_*` records a Write at the LDS destination.
`global_store_async_from_lds_*` records a Read at the LDS source.
An original `s_wait_asynccnt 0` must follow each transfer in the issuing block
before another memory operation, synchronization or control flow. The guest
wait completes the transfer, and the saved site facts identify its original PC.
Cross-wave ordering requires a qualified workgroup barrier and the peer
completion records. Two overlapping Read observations produce no conflict.
Replay requires the full range to fit in the dispatch's LDS allocation and
marks coverage incomplete if it does not.

On gfx1250/w32, `tensor_load_to_lds` records sampled LDS Writes and
`tensor_store_from_lds` records sampled LDS Reads for ordinary dense, gather/scatter and
iterated transfers. D0 and D1 name SGPR groups. D2 and D3 must both be
NULL or both name SGPR groups. A D3 selector equal to D2 denotes an unused
D3 in dense mode and repeats the index group in gather mode. A same-block scalar move
or AND with a constant must prove D1's atomic-barrier enable clear before
site selection. Loads also require a clear multicast mask. Stores ignore
that mask. The original kernel must drain `s_wait_tensorcnt 0` in the issuing
block before its next memory operation, synchronization or block exit.
That wait completes the DMA. A kernel that prepares store input with a DS
producer must separately ensure the input is ready at issue, for example
with a guest DS drain after a same-wave write.

For a three-wave pipeline, wave 0 can load a dword into LDS at byte 32 and
wait for TENSORcnt. After all three waves complete a workgroup barrier,
wave 1 can read that dword, add to it and write the result at byte 64.
A second workgroup barrier, with its original zero DS drain before the
signal, publishes that write to wave 2's tensor store. The store's own
TENSORcnt wait completes its transfer to global memory. Removing either
barrier leaves the corresponding sampled pair unordered when the remaining
journal is complete. A missing completion on any required wave leaves a
pair unresolved when that barrier is its only ordering witness. Both the
DMA and the barrier completion callback operate with empty guest EXEC.

The callback runs at issue even with empty guest EXEC. It reads the element
width (1, 2, 4 or 8 bytes), tile dimensions and LDS base from the guest descriptor.
A load writes zero for elements outside the global tensor. A store skips
those elements, so only coordinates within every global dimension can
contribute LDS Reads. Gather and scatter use explicit 16- or 32-bit global
row indices and place rows contiguously in LDS, including repeated indices.
ConSan checks each index independently, as the simulator does. For a scatter
with row bound two and indices `[3, 1]`, only the second LDS slot is eligible
for a sampled read. On physical gfx1250, out-of-bounds handling is guaranteed
only for nondecreasing indices. [CDNA5 ISA, section 10.11.3.2](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna5-instruction-set-architecture.pdf#page=152)

Load padding inserts holes in the LDS stream. For iterated loads, ConSan
restarts the padding counter for each tile, following
[rocjitsu's simulator convention](https://github.com/ROCm/rocm-systems/issues/14661).
The ISA describes padding within a tile and the increment between tile starts
and leaves the padding counter state between iterations unspecified.
[CDNA5 ISA, sections 10.11.2 and 10.11.3.1](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna5-instruction-set-architecture.pdf#page=150)

Dense 2D and 3D iteration advances the LDS base by the descriptor increment
in elements, which may be zero. Null tensors, empty supported tiles and
fully masked stores record no accesses.

Each of the wave's 32 sampling lanes selects a tile element and an
iteration deterministically from the dispatch, wave, site and phase.
The cell policy filters their starting addresses before the address-group
quota is applied. The report labels the participant mask `tensor_samples`.
Several sample bits at one address represent one wave operation. A supported
tile with at least one LDS access sets `tensor_element_sampling` and leaves overall coverage
incomplete. Recorder loss is reported separately. An unsupported layout or
transfer whose accessed bytes exceed the dispatch's LDS allocation also leaves coverage incomplete.
These cases produce no tensor records. The layout budget is 2^20 elements
including all iterations, matching simulator materialization.

The gfx1250 application subset also admits the specific dense F16 WMMA,
integer VOP3/VOPD address arithmetic, and ordinary buffer load/store forms used
by the pinned prefill matmul. VOPD admission checks both slots. The only admitted
mode write sets `MODE.REPLAY_MODE` to one; it leaves VGPR bank selection unchanged.
The only hardware-status read selects stable cluster geometry, excluding mutable
in-flight counters. LDS-transfer buffer forms remain unsupported.

ConSan opts into shared CDNA5 callable spacing: eight full-mask `v_nop`
instructions precede every envelope VGPR access, including backups and argument
copies. This conservatively covers the supported F16 WMMA/TRANS hazard table.
The same envelope is retained for boundary-only FP32 WMMA qualification;
spacing is not used as a proof of operand-cache preservation at interior sites.
Other matrix families and packed-permute adjacency remain rejected. Copied
probe bodies still cannot contain matrix/TRANS producers. Memory waits alone
would not establish this register spacing. A terminal `MSG_DEALLOC_VGPRS` and
immediately adjacent `s_endpgm` are replayed together after the exit callback,
while the original register allocation remains available. Branches into the
second instruction are rejected by checked editing.

A static LDS instruction can execute many times. Within a wave, its site and
dynamic access sequence identify one execution; all address groups from that
execution share the sequence. A separate phase counts completed guest barrier
waits. For example, a producer/consumer loop needs two kinds of ordering:

```text
producer store(i) -> B0(i) -> consumer load(i) -> B1(i) -> producer store(i+1)
```

B0 publishes the producer's value before the consumer reads it. B1 lets the
consumer finish before the producer reuses the location. Distinguishing each
barrier's occurrence prevents a completion from another iteration from being
used as evidence for either relationship.

The analyzer derives ordering from matching barrier completions supplied by
every required wave, including waves with no retained LDS accesses. Probes
record completion only after the unchanged guest wait; probe execution and
numeric phase differences alone cannot establish synchronization. Access
positions must agree with both the qualified program and retained completions.

For a conflicting cross-wave pair, the result is:

- **Ordered:** a common completion places one access before the other.
- **Unordered:** both accesses lie in the same closed synchronization interval.
  Matching adjacent completions bound that interval; entry and a fully validated
  exit can supply the first and last boundaries. In the no-synchronization
  profile, qualification itself rules out ordering between valid endpoints.
- **Unresolved:** missing or contradictory evidence prevents either conclusion.
  A contradictory access position cannot be certified using another boundary.

### Static site sampling

**Site selection** is the LDS profile's prepare-time sampling of original
access instructions. Selecting fewer sites reduces the number of access probes and
the access recording space allocated per wave. Preparation first qualifies
the complete original entry, including FLAT classification and barrier
checks. All eligible accesses share one ordinal sequence in original `.text`
byte-offset order, starting at zero in each selected entry. This includes
native LDS and Group-FLAT instructions, direct-to-LDS loads, async transfers,
and tensor transfers. FLAT exclusions consume no ordinal. Each selected entry
needs at least one eligible access before sampling.

The prepare CLI controls site selection with `--site-stride=N` and
`--site-offset=R`. It selects an instruction when `ordinal % N == R`. Both
values are unsigned 32-bit integers with `N > 0` and `0 <= R < N`. The offset
`R` is a remainder in the ordinal sequence. Every selected entry in the
image uses the same settings. The default site selector `(1, 0)` selects
every eligible site and adds no site-selection metadata. The artifact and
selection profile still reflect the effective workgroup and cell selectors.

For example, with three eligible sites, `--site-stride=4 --site-offset=1`
selects only ordinal 1. That instruction gets a probe and becomes site ID 0
in the recording layout. The other two instructions remain in the guest
program and execute without access probes. The decision applies to every
execution of each instruction. Changing the offset to 3 selects zero access
sites. Prepare still inserts entry, exit and qualified barrier completion
probes.

In the gfx950 [`direct_lds_correct` fixture](../tests/patch/consan/fixtures/direct_lds.s),
the eligible sites in order are `buffer_load_dword offen lds`,
`buffer_load_dwordx4 offen lds`, `ds_read_b32`, and `ds_read_b128`.
`--site-stride=4 --site-offset=1` selects only the second load, at original
`.text` byte offset 104. Both peer reads execute without access probes.

In the gfx1250 [`tensor_load_b32_overlap` fixture](../tests/patch/consan/fixtures/tensor.s),
ordinals 0, 1, and 2 are the tensor load, the issuing wave's payload read,
and the peer wave's byte read. With `--site-stride=3`, `--site-offset=1` selects
the payload read and `--site-offset=2` selects the peer read.

The analyzer's `entries[].site_selection` object describes the saved static
selection for each selected entry.

- `stride` and `offset` are the effective prepare settings.
- `eligible_sites` is the count before sampling.
- `selected_offsets` lists original `.text` byte offsets with access probes.
- `excluded_offsets` lists original `.text` byte offsets that passed
  qualification but were skipped by the sampling rule.

For a captured execution of an entry with any sampled-out sites,
`coverage_complete` is false even when recording loss is zero. Sampling
exclusions describe which eligible instructions received no access probe.
Recording loss describes observations or barrier completions that probes
could not retain at runtime.

### Workgroup sampling

Each workgroup has its own LDS and barrier ordering evidence. Workgroup
sampling skips access recording and barrier journaling together for groups
outside the sample. Site sampling independently controls which access
instructions have probes. The dense workgroup setting `(1, 0)` records
every admitted workgroup. See [sampling presets](#sampling-presets) for
the LDS prepare defaults. The execution-trace profile records all its
admitted workgroups.

Set `--workgroup-stride=N` and `--workgroup-offset=R` at prepare time. `N`
must be a power of two from 1 through 16777216, with `0 <= R < N`.
Preparation stores the selector with each selected entry. A setting other
than `(1, 0)` is encoded in the entry facts and included in the image
selection profile.
For an admitted 1-D grid, let `H` be the XOR of workgroup X and both 32-bit
halves of the dispatch serial. A workgroup is selected when
`((H ^ (H >> 16)) * 0x85ebca6b) & (N - 1)` equals `R`, using unsigned 32-bit
arithmetic.

The serial lets a fixed selector visit different X coordinates on successive
dispatches. For example, with two workgroups and `(2, 0)`, serial 1 selects
X=1 and serial 2 selects X=0. The rule adapts the mix used by the prototype's
in-probe workgroup selector to a 1-D grid. Its shift and multiply match the
opening steps of MurmurHash3's `fmix32`.
The fixed integer formula lets replay recompute and verify the same mask
across processes and builds. A change to the mapping must preserve the
ability to replay captures written with the current rule.

To sample a particular workgroup on the first recorded dispatch, compute
its residue using serial 1 and pass that value as the offset. For example,
with stride 2048 and at least two workgroups, offset 0 selects X=1 on that
dispatch. A valid offset can be unreachable: offset 2 selects no workgroup
for serials 1 through 1024 (the capture limit) and X coordinates 0 through
15 (the grid limit). A fresh capture starts again at serial 1, so rerunning
the same capture repeats the selection for the same dispatches and grids.

The host computes the mask once per launch. Access and barrier probes read
their workgroup's bit before updating records. All workgroups execute the
original accesses and barriers, and entry and exit still identify every wave.
The report allocates and saves rows for the full grid. Workgroup sampling can
reduce the number of probe writes while leaving the per-dispatch report size
the same for a given grid and site layout.

The analyzer reports `executions[].workgroup_selection` with `stride`,
`offset`, `selected_x` (the X coordinates chosen by the rule), and
`observed_x` (those with valid access observations). A dispatch may select
zero workgroups. Replay expects barrier evidence only from selected groups
and checks that excluded rows have no access or barrier evidence. Excluding
any workgroup makes that execution's `coverage_complete` false without
adding recorder loss.

### LDS cell sampling

Use `--cell-stride=N` and `--cell-offset=R` to sample LDS addresses
independently of the site and workgroup selectors. The same bounds and
dense setting `(1, 0)` apply. All waves select effective starting byte
addresses for which `((address >> 2) & (N - 1)) == R`. The recorder filters
lanes before grouping their addresses. In a selected workgroup with starts
0, 4, 8, 12 and 16, (8, 4) retains byte 16 in the first slot. To reproduce
this on a single-workgroup grid, use
`--sampling-preset=max --cell-stride=8 --cell-offset=4`. The preset keeps
the workgroup selected while the explicit cell options filter its accesses.

A fully excluded access consumes neither a sequence number nor a group
reservation. A dual instruction uses one base reservation if either element
qualifies, and replay expands only the selected elements. A sampled transpose
also saves the selected physical request mask, independently of guest EXEC.

Replay reports the resolved cell selector per selected entry and the LDS
extent, addressable starting cells, and selected starting cells per
workgroup for each execution. These counts describe the address space. A sparse
selector limits coverage even in a run with zero recorder loss. The
capture does not count all executed accesses to excluded cells. Detection
compares the original byte widths of retained accesses. For example,
a 12-byte write at byte 16 overlaps a 4-byte write at byte 24, and (2, 0)
selects both starting cells. With stride 4, their starting cells select
different offsets (0 and 2), so sweeping all offsets can still miss the
pair even with zero recorder loss. Barrier journaling follows workgroup selection
for every wave, including those with no selected access.

### Sampling presets

For the LDS analysis profile, both prepare command forms accept
`--sampling-preset=NAME` to set the workgroup and cell strides together.
Names are case-insensitive, and all preset offsets are zero. Omitting the
preset applies `default`, which uses stride 256 for both selectors and can
select no workgroups in a small grid.
Use `--sampling-preset=max` to record all admitted workgroups and starting
cells within the recorder limits.

| Preset | Workgroup stride | Cell stride |
| --- | ---: | ---: |
| `low` | 1024 | 1024 |
| `default` | 256 | 256 |
| `high` | 16 | 16 |
| `higher` | 1 | 4 |
| `max` | 1 | 1 |

Individual workgroup and cell flags override only the specified fields,
in any order. For example, `--cell-offset=3 --sampling-preset=higher`
selects every workgroup and starting cells 3, 7, 11, and so on. For the
prototype's coupled runtime override, use `--runtime-stride=N` or
`--runtime-offset=R`. Either option applies one stride and offset to
both selectors. An omitted coupled stride inherits the effective preset's
workgroup stride, and an omitted offset is zero. Prepare
rejects mixing any coupled and individual runtime flags, even when their
values agree. Static site selection is independent of both forms.
Preset and override flags replace the prototype's environment settings
at prepare time. Artifacts identify the effective policy, so equivalent
settings produce the same probes and facts. Recorder quotas still apply
at every density. The execution-trace profile rejects explicit sampling
controls and does not apply these presets.

### Bounded recording and coverage

For LDS analysis, prepare selects the number of address groups retained per
wave and access site. The default is four. `--address-groups-per-site=G` accepts
a power of two from one through the selected entry's wave size. For example,
try eight when an earlier capture reports address-group exhaustion and the
additional storage is appropriate. The artifact and capture save the resolved
quota, and replay reports it as `address_groups_per_site` on each selected entry.

For an acyclic instruction, the probe records the first G distinct addresses.
For a repeated instruction, the lowest active lane of each address group
selects an immutable bank with `ctz(mask) % G`. The first record claims that
bank. A later group mapped to the same bank counts as loss even if other
banks are empty. Increasing G leaves repeated lane-0 accesses in bank zero.

Moving from four to eight slots adds 256 bytes per site per wave row. For
example, two sites and two waves with no barriers use 1,216 bytes at four
and 2,240 bytes at eight. A report that exceeds the size limit is rejected.

Each wave separately retains its first sixteen barrier completions. Later
barriers continue executing and contribute synchronization loss without
overwriting earlier witnesses. Sequence, phase and loss counters saturate
rather than wrap; a saturated access phase has unknown ordering position.
The [saved contract](../lib/rocjitsu/src/rocjitsu/code/consan/contract.h) defines
the shared record layout and capacity rules.

Loss limits coverage to the retained observations and synchronization intervals.
It does not revoke a conclusion whose required evidence remains valid: an
early closed interval can still confirm an unordered pair after later journal
loss. Same-instruction store collisions use exact address and lane-mask evidence
independently of barrier position. Capacity loss is reported separately from
malformed-evidence integrity issues.

By default, the analyzer reports every observed same-instruction store
collision. To suppress collisions for an intentional same-value store, replay
the same capture with `--suppress-uniform-store-collisions`. Prepare can prove
native single-range B8, B16, B32, B64, B96, and B128 stores on gfx942 and
gfx950 wave64 (`ds_write_*`), gfx1100 and gfx1201 wave32 or wave64, and
gfx1250 wave32 (`ds_store_*`). A plain four-byte `v_mov_b32` of an SGPR or
inline constant establishes uniform bytes in a VGPR. The entire address and
all bytes selected for the payload must be uniform in the store's active
lanes. B96 and B128 require three and four complete payload words,
respectively. Each word can come from a different broadcast.

B8 and B16 select the low byte or halfword. Their `_d16_hi` variants select
bits 23:16 or 31:16. A native D16 load invalidates its destination half. Bytes
already uniform in the opposite half stay uniform under both the preservation
and SRAM-ECC zeroing behaviors described above. A plain register shift
(`v_lshlrev_b32` or `v_lshrrev_b32`) by inline 8 carries each previously
proved byte to its new position. For example, a high-half load into a
broadcast word followed by a right shift of eight leaves byte zero proved for
a B8 store. Byte one comes from the loaded half and a B16 store still reports
its collision. The proof tracks bytes derived from the broadcast within one
basic block. A register clobber or possible EXEC expansion invalidates it,
including expansion into lanes 32–63 on wave64.

The proof assumes the original program orders register dependencies as required
by the target ISA. For example, an asynchronous load into a VGPR must complete
before a VALU broadcast overwrites that VGPR. A wait at the store occurs after
both instructions. The [waitcheck reference](sphinx/reference/waitcheck.md)
describes how to check the original code object for these hazards.

Two-address B32/B64 stores, including stride-64 forms, keep their collision
diagnostics for both range ordinals. Each range uses its own displacement and
DATA0 or DATA1 payload, subject to the target's coincident-offset rule.
Group-FLAT B16 (low/high), B32, B64, and B128 stores also keep their observed
collisions. Shared-aperture proofs, selected-high or helper assumptions, and
gfx1250 scalar-base addressing qualify the LDS range. Uniform-store suppression
would additionally require the full effective address and selected payload
for that form.
Captures without uniform-store proofs keep their original findings under either
policy.

JSON records the effective option in `suppress_uniform_store_collisions` and
identifies each proved original site under its entry's `uniform_store_proofs`.
`raw_collision_groups`, `suppressed_collision_groups`, and `collision_groups`
count observed, suppressed, and remaining groups. The corresponding
`*_lane_pairs` counts measure pairs of lanes. A suppressed self-collision
still supplies a write observation for cross-wave read/write and write/write
checks.

The analyzer keeps ordered, confirmed unordered, and unresolved pairs separate.
Only confirmed conflicts trigger `--fail-on-findings`; incomplete coverage alone
does not. `coverage_complete` describes the captured selected
executions. `provided_entry_coverage_complete` additionally requires an observed
execution for every selected entry and a valid LDS no-probes certificate for
every native entry in the supplied image. An unrequested or blocked native entry
leaves this wider coverage incomplete. For LDS captures, `--require-complete`
checks `provided_entry_coverage_complete`, including these owning-entry gaps.
Zero findings with missing evidence does
not establish that unobserved accesses were safe.

## How to use

This example runs a **gfx1250 wave32** assembly fixture with 64 threads in one
workgroup through the rocjitsu simulator; no physical gfx1250 GPU is required.
The AMDHSA code-object image, entry, target, and wave mode must match the
simulator configuration. A runner option does not change an image's wave mode.

ConSan preserves code-object V3 through V6 images with their corresponding
metadata versions (1.0 for V3, 1.1 for V4, 1.2 for V5/V6), matching shared BI's
modern kernel-descriptor family. V3 resolves its target from the ELF machine;
an explicit metadata target must still agree. These use the same concrete target
profiles and entry/resource checks. V6 selected entries support no cluster
requirement or unit clusters; nonunit cluster requirements remain native-only.
Generic processor targets require target resolution that is not provided by
the concrete profiles. Legacy V2 and unknown versions remain unsupported.

The [controlled HSA runner](../tests/patch/consan/consan_hsa_runner.cpp) supplies this
fixture's argument bindings, controlled queue, nonoverlapping bounded 1D
launch, and explicit finish protocol. It is the example application, not a
general application launcher; other integrations must meet the runtime
admission conditions linked above.

The [assembly fixture](../tests/patch/consan/fixtures/native_lds.s) has this logic
for the selected `native-1.hsaco`. This is a logical sketch, not compilable HIP
input:

```text
one workgroup, two wave32 waves
wave 0, lane 0: write a 32-bit value to LDS byte offset 0
wave 1, lane 0: read 32 bits from LDS byte offset 0
no workgroup synchronization; inter-wave execution order is unspecified
```

The racing read has no required value; the finding is based on the observed
conflicting accesses.

### Build and setup

Follow [building.md](building.md) for general prerequisites and build setup.
Use a configured build from this checkout, with its ROCm SDK environment active.
This simulator example requires Linux, HSA headers/runtime, and the AMD
assembler/linker for the original assembly fixture. Preparation additionally
requires `amdclang++` and `clang-offload-bundler` to build its callable probes.
The phase components are:

- **Offline preparation:** `rj_consan_prepare`, enabled by
  `RJ_BUILD_CONSAN_COMPILER=ON`.
- **Execution and capture:** `libhsa_consan.so`, enabled by
  `RJ_BUILD_CONSAN_RUNTIME=ON`. The example uses `consan_hsa_runner` as its
  application and `rocjitsu` to launch it in the simulator.
- **Offline diagnosis:** `rj_consan_analyze`, enabled by
  `RJ_BUILD_CONSAN_ANALYZER=ON`.

Enable `BUILD_TESTING=ON` for the runner and fixtures. Use a full build to also
obtain the simulator launcher, its `librocjitsu.so` runtime, and the target
fixture. Preserve the build's compiler, SDK, and sanitizer settings. Run from
the repository root, selecting your configured directory for `consan_build`:

```bash
consan_source="$PWD/emulation/rocjitsu"
consan_build="$consan_source/build"
cmake -S "$consan_source" -B "$consan_build" \
  -DBUILD_TESTING=ON \
  -DRJ_BUILD_CONSAN_COMPILER=ON \
  -DRJ_BUILD_CONSAN_RUNTIME=ON \
  -DRJ_BUILD_CONSAN_ANALYZER=ON
cmake --build "$consan_build" --parallel 4
```

Set the paths and plugin environment in the same shell. This selects the
target-specific assembly image and a new directory for artifacts and capture;
the launcher passes the plugin settings to the runner.

```bash
consan_prepare="$consan_build/tools/rj_consan_prepare"
consan_analyze="$consan_build/tools/rj_consan_analyze"
consan_launcher="$consan_build/tools/rocjitsu/rocjitsu"
consan_runner="$consan_build/tests/patch/consan/consan_hsa_runner"
consan_plugin="$consan_build/lib/rocjitsu/src/rocjitsu/hooks/consan/libhsa_consan.so"
consan_original="$consan_build/tests/patch/consan/fixtures/targets/gfx1250/wave32/native-1.hsaco"
consan_config="$consan_source/configs/gfx1250_mi455x.json"
consan_example=$(mktemp -d "${TMPDIR:-/tmp}/consan-example.XXXXXX")

export HSA_TOOLS_LIB="$consan_plugin"
export RJ_CONSAN_PLUGIN_PATH="$consan_plugin"
export RJ_CONSAN_ARTIFACT_DIR="$consan_example/artifact"
export RJ_CONSAN_CAPTURE_PATH="$consan_example/capture.bin"
```

### 1. Offline preparation

```bash
consan_preparation=$("$consan_prepare" \
  "$consan_original" gfx1250 "$RJ_CONSAN_ARTIFACT_DIR" --entry lds_producer_consumer \
  --sampling-preset=max)
export RJ_CONSAN_SELECTION_PROFILE=$(printf '%s\n' "$consan_preparation" | \
  sed -n 's/^selection_profile=//p')
```

This example uses `max` so the fixture's workgroup and LDS cell are selected.
For a sampled run, choose a [preset](#sampling-presets) or set
[site](#static-site-sampling), [workgroup](#workgroup-sampling), and
[LDS cell](#lds-cell-sampling) selectors as needed. Use the
`selection_profile` printed by that preparation.

The artifact destination must be new. The runtime verifies that this artifact
matches the exact original image and the independently configured selection
profile. `RJ_CONSAN_SELECTION_PROFILE` must be the 64 hexadecimal digits printed
by the intended preparation command. Missing/malformed or different profile
configuration rejects loading; the runtime does not infer a variant by symbol
name or copy its expected profile from the artifact it is checking. The old
single-entry positional CLI remains an explicit convenience that emits the same
new image-facts format.

The producer contract now stores the resolved address-group quota explicitly.
Use matching versions of prepare, runtime, and analyzer. Regenerate prepared
artifacts and captures when moving to this contract.

### 2. Execution and capture

```bash
"$consan_launcher" --config "$consan_config" -- \
  "$consan_runner" \
  "$consan_original" lds_producer_consumer 1 observe \
  --target gfx1250 --wave-size 32 --threads 64
```

The runner loads the **original** image; the plugin supplies the replacement.
The ConSan plugin produces the capture inside this simulated application run.
The runner calls [rj_consan_finish()](../lib/rocjitsu/src/rocjitsu/hooks/consan/api.h)
before HSA teardown; no separate finish command is needed. Successful execution
and capture return runner exit 0 and publish `RJ_CONSAN_CAPTURE_PATH`. Existing
capture files are not overwritten.

### 3. Offline diagnosis

```bash
"$consan_analyze" "$RJ_CONSAN_CAPTURE_PATH" --examples 1
```

The analyzer writes JSON to stdout and returns exit 0 when the report is written
successfully, including this race example. To make observed conflicts fail a CI
step, add `--fail-on-findings`; this example then returns 1 with the same JSON.
To also require complete provided-entry coverage, add `--require-complete`.
The result includes:

```json
{
  "verdict": "findings",
  "target": 1250,
  "wave_size": 32,
  "cross_wave_pairs": 1,
  "ordered_pairs": 0,
  "collision_groups": 0,
  "coverage_complete": true
}
```

Static facts identify the write/read sites; captured observations place them
in different waves at LDS offset 0, each with lane 0 participating. Joining
those facts produces one conflicting record pair, `cross_wave_pairs: 1`, with
no same-instruction store collision. The example includes original instruction
positions and lane masks. `--examples 1` limits displayed examples per check per
execution without changing counts or coverage.

Findings describe conflicts among valid observations; coverage describes how
fully the admitted scope was observed. Findings can coexist with incomplete
coverage. Zero findings, even with `coverage_complete: true`, does not prove
that the application is race-free or that another run has the same result.
Always inspect coverage independently of the verdict and exit code.

The closed capture can be analyzed again without images or application state.
For LDS captures, `lds_analysis` is `performed` only when at least one selected
execution was analyzed; an empty execution list reports `not_performed` and
incomplete coverage. An executed dispatch with no committed LDS observations
still counts as analysis performed. Neither status alone triggers
`--fail-on-findings`; an empty execution list does trigger `--require-complete`.

A native `no_probes_needed` entry carries a versioned LDS certificate in its
owning image facts. The original image SHA256 and entry key bind its identity;
its instruction count, reachable code extent, and canonical original-code
SHA256 describe the compiler's absence proof. Admission with the original image
checks that digest against the recorded native ranges. Offline replay validates
the certificate's shape and owning image/entry metadata without requiring the
original HSACO. As with other compiler facts, this is trusted producer evidence,
not an independent security attestation of an arbitrary binary. It does not
create an execution or an LDS verdict. An image containing only such entries
remains native-only and publishes no capture.

The default exit status reports whether diagnosis produced its output; findings
and coverage remain separate result fields. Existing scripts that used exit 1
as a findings gate must now pass `--fail-on-findings`. Scripts that also require
complete coverage must pass `--require-complete`. Input/analysis errors return 2,
and the native analyzer returns 3 on output failure. See the
[analyzer CLI](../tools/rj_consan_analyze.cpp) and
[analysis results](../lib/rocjitsu/src/rocjitsu/code/consan/analysis/lds_race.h)
for option, status, and result details.

Entry names must be valid UTF-8 for JSON output. Preparation rejects malformed
names before publishing an artifact. The analyzer checks saved captures and
rejects malformed names with input-error exit 2 before writing JSON. Binary
capture retains the original name bytes. ASCII and valid UTF-8 names keep their
original spelling.

## Multiple disjoint entries

Use repeated `--entry` options to select entries in one whole image:

```bash
"$consan_prepare" original.hsaco gfx1250 new-artifact-directory --entry mk_a --entry mk_b \
  --sampling-preset=max
```

A/B share one prepared ELF and one image table; an unselected C retains its native
ABI/resources. Keep the printed selection profile with the exact original and
prepared identities in the launch configuration. A bound symbol's kernarg
alignment query reports `max(original metadata alignment, ROCr alignment)`,
matching packet admission. Metadata alignment 8 with ROCr alignment 16 reports 16;
metadata alignment 32 with ROCr alignment 16 reports 32. Use the bound symbol's
reported alignment when reserving kernarg slots.

The registered `ConSanMultiEntrySim.SelectedAB` integration control runs the
[whole A/B/C assembly fixture](../tests/patch/consan/fixtures/multi_entry.s) with
one real load, A→B→C→A dispatches, different A/B argument/resource demands,
independent guarded CPU output oracles, selected facts/observation attribution,
and native accounting. It removes original/prepared artifacts before fresh-process
analysis. `ConSanMultiEntrySim.WrongProfile` checks that a different configured
profile cannot publish a successful capture. Run these with the required test
dependencies built; they do not establish toy Llama or physical-GPU support.

The analyzer reports an image entry/disposition table and each selected
execution's EntryKey/name. Decoder checks reject unknown/native keys and
inconsistent facts/extents. Local guest ID zero does not independently prove
entry provenance if a fabricated key selects another entry with an identical
layout; correct attribution depends on the runtime's validated kernel-object
binding. Checksums preserve recorded bytes, without providing a security
attestation of guest identity.

### Toy Llama prefill integration

The Release CI lane runs one bounded toy Llama TP1 prefill through the
production ConSan plugin. It reuses the three-layer model, fixed weights,
tokens, and numerical oracle from
[`iree-test-suites` at `08a7187a`](https://github.com/iree-org/iree-test-suites/tree/08a7187a92d6496e50c7f2f7fb0251711990ed09/sharktank_models/llama3.1).
The model inputs stay upstream; they are not generated or downloaded while the
application is running.

The [integration driver](../tests/patch/consan/consan_iree_prefill_e2e.py) compiles
the model once and uses ROCr's existing `LOADER_OPTIONS_APPEND=-dump-code`
option during the original baseline to save its model and native helper code
objects in a private shared fixture. CI then runs two separately reported tests:
execution trace for the original two entries, and LDS analysis for
`prefill_bs1$async_dispatch_3_matmul_Dx128x256_f16xf16xf32`. Both tests reuse the
same compiled VMFB and numerical baseline, validate the fixture's owning build,
tool hashes and input hashes, and check complete logits and capture finalization.
Each test copies original inputs into its own private case directory. Its fresh
analyzer replay hides only that case's inputs and prepared artifact, preserving
the shared fixture and sibling test. The LDS CI step depends on successful setup,
so it still runs when the trace test fails.

The trace requires 9 selected executions producing 99 entry/exit rows, with
2 selected and 53 native-uncovered entries. Its result retains
`lds_analysis: not_performed`. The additional LDS result must report
`lds_analysis: performed`, six selected matmul executions with valid
observations and barrier-ordered pairs in each, application completion evidence,
and no rejected records or integrity events. The 54 other model entries remain
native-uncovered in this LDS run. The LDS case uses `--sampling-preset=max` to
include every admitted workgroup and starting cell within recorder limits.
Each execution retains 4,608 observations (72 physical dual-range sites, four
base groups and eight waves) and reports 576 address-group losses. Those losses
keep `coverage_complete` false. The checks establish analysis of the selected
observations on the simulator.

The LDS test also runs an all-image subcase through the coordinator with
`--sampling-preset=max` so its oracle covers every admitted workgroup and
starting cell. It attempts all 55 model kernels and all 13 helper-image entries,
classifies 1 entry as instrumented, 60 as `no_probes_needed`, and 7 as
blocked, and executes the resulting
selected/native catalog against the same VMFB and numerical baseline. The
aggregate requires performed LDS analysis and observed memory evidence. Ordered
composition retains the earlier `dispatch_2_matmul_Dx256x256` entry, with four
executions retaining 9,216 observations and reporting 1,152 address-group losses
each; the later separately tested matmul cannot fit the combined branch range
and remains native with that explicit reason. All actual coverage gaps remain
visible rather than being called full-model coverage. A fresh index analyzer
must reproduce the result after original images, prepared images, and the runtime
catalog are hidden. The index and capture files own this replay.

After both independent tests succeed, their combined result writes `coverage-report.json` and
`coverage-report.txt` beside `result.json`, and prints the text report. The
report keeps the trace control, pinned LDS control, and automatic all-image
execution separate. Each case saves its own capture summaries and preparation
reports; aggregation merges those scopes without replacing the sibling evidence.
A failed case remains independently visible and cannot produce a success report.
Entry inventory, requested preparation, excluded entries,
instrumented entries, and captured dispatches are different counts. Native
entry dispatch counts remain unknown because these captures only record selected
executions; a native entry in the inventory is not evidence that it ran.

Preparation exclusions retain each entry's first reason. They describe a
best-effort native outcome rather than a count of compiler process failures.
The report also separates static LDS access and barrier probe sites from dynamic
observations, and records race/collision findings alongside loss and coverage.
`lost_occurrences` already includes address-group loss, so those counters are
not added as independent losses. No observed findings with incomplete coverage
does not establish race freedom. LDS entry/exit callbacks are not counted from
the access-site facts, which do not carry those boundary mappings.

The saved-result command reads the combined `result.json` from the fixture
root. It requires both control analyses (`analysis` and `lds_analysis`).
Older combined results without `all_images_analysis` still show both controls
and mark the all-image run unavailable (`runs.all_images` is `null` in JSON).

```bash
python emulation/rocjitsu/tests/patch/consan/consan_prefill_report.py \
  --result /path/to/toy-llama-run/result.json --output /path/to/report
```

The command formats saved analyzer output without recompiling or running the
application or analyzer. It reports unavailable preparation and static-site
counts as unknown. The text report shows completed and expected trace rows
alongside entry and exit event counts.

The test uses the checkout's own build and pinned ROCm SDK, Python 3.12, and a
separate environment with IREE compiler/runtime `3.13.0rc20261006`, NumPy, and
pytest. The exact wheel pins and hashes are in the
[CI workflow](https://github.com/ROCm/rocm-systems/blob/develop/.github/workflows/rocjitsu-corpus-tests.yml). The shared
setup and two tests run as separate Release steps rather than being repeated by
full CTest and required-ConSan selection. Each application uses four simulator
CPU threads. A 60-second command budget covers compilation, baseline, and both
cases. Setup records elapsed command time. The first case reserves half the
remaining time for its sibling, and the second may reclaim unused time.
Command deadlines round down to milliseconds and include TERM grace. Each case
saves its actual elapsed command time and success or failure independently.
When the first case overruns during shutdown or supervisor cleanup, its charge
is capped at its allocation so the second can still run. Fixture consumers
must run sequentially. Environment installation/download time is separate.

After building the ConSan tools and test dependencies, run from the repository
root with the pinned upstream checkout available:

```bash
/path/to/prefill-venv/bin/python \
  emulation/rocjitsu/tests/patch/consan/consan_iree_prefill_e2e.py \
  --source emulation/rocjitsu --build emulation/rocjitsu/build \
  --suite /path/to/iree-test-suites/sharktank_models/llama3.1 \
  --root emulation/rocjitsu/build/Testing/ConSanPrefill \
  --cpu-thread-budget 4 --timeout 60
```

The default `--case all` performs setup once, attempts both cases even if the
first fails, writes each case's `result.json`, then reports the combined result.
For independent invocations, use `--case setup --fixture /new/private/fixture`,
then `--case trace --fixture /new/private/fixture` and
`--case lds --fixture /new/private/fixture` with the same source/build, thread and
budget arguments. Setup publishes `fixture.json` only after compilation and the
baseline pass. Trace and LDS keep separate `commands.json`, captures, prepared
artifacts, replay results, and failure diagnostics under `trace/` and `lds/`.
The automatic all-image artifacts and capture index stay under `lds/all-images/`;
their replay shares the LDS case's budget and does not run as part of trace.
Neither case silently treats missing or failed setup as a passing test.

### Tensile library GEMM integration

The [Tensile integration harness](../tests/patch/consan/consan_tensile_e2e.py) targets
one original FP32 hipBLASLt library kernel on gfx1250, invoked through
`torch.addmm` with the hipBLASLt backend explicitly selected. Its inputs are
33-by-65 and 33-by-65 matrices and a 33-by-33 bias. Binary fractions give an
independent CPU FP64 oracle with exact equality after conversion to FP32.
The driver checks that reusing the first row of the right matrix changes
every output column after the first, including the tail column.
This exercises a Tensile-generated library kernel through its real frontend;
it is separate from the standalone TensileLite client recipe.

Use the Torch pin declared as `TORCH_VERSION` in the
[application driver](../tests/patch/consan/consan_tensile_driver.py) and the
simulator SDK pin declared as `ROCJITSU_SIMULATOR_SDK_VERSION` in the
[corpus workflow](https://github.com/ROCm/rocm-systems/blob/develop/.github/workflows/rocjitsu-corpus-tests.yml).
Install these dependencies, NumPy, and the matching gfx1250 hipBLASLt/rocBLAS
assets in a compatible Python environment owned by this checkout.
The harness does not download dependencies at runtime or substitute another
worktree's rocJitsu build. `--python` selects the Torch interpreter and
`--rocm-root` supplies its SDK library assets; the defaults also accept
`RJ_CONSAN_TENSILE_PYTHON` and `RJ_CONSAN_TENSILE_ROCM_ROOT`. The SDK option
sets the library search paths only for Tensile processes, including the
`hipblaslt/library/gfx1250` target suffix and corresponding `rocblas/library`.

Like the prefill test, it saves original images using ROCr's existing dump
option, prepares the selected image, then runs the unchanged application
through the production plugin. LLVM readelf independently records the original
and prepared ELF ABIs, kernel symbols and descriptor file offsets. The
harness's `classify_images` checks own the pinned original identities, required
code-object ABIs and exact helper/catalog inventories. The selected image must
retain its original ABI. Both helper inventories remain native and uncovered;
the test does not claim that every helper entry executes. The test requires
all 1089 output elements to match the CPU oracle and the original application's
output, explicit confirmation that the tool loaded, a successful finish,
four selected 128-thread workgroups in a 512-thread 1D grid, and sixteen
complete GPU entry/exit rows. A fresh
analyzer validates the published closed capture and must produce byte-identical
output while the test's original images and prepared artifact are unavailable.
Its trace result does not perform LDS analysis.

Both Torch launches set `GPU_FORCE_BLIT_COPY_SIZE=0` so CLR uses SDMA for
the small host transfers. The default staging kernels attach nonzero dispatch
completions, which require separate ROCr qualification. The harness keeps
tracked completions disabled and sets `DEBUG_CLR_AQL_DEV_QUEUE=0` and
`DEBUG_CLR_DEV_SIGNALS=0` for system-memory queues and host signals.

The instrumented Torch launch explicitly sets `HSA_TOOLS_DISABLE_REGISTER=1`,
matching its qualified tool-loading environment. This ROCr control disables
automatic tool registration while retaining the explicit `HSA_TOOLS_LIB`
plugin. The driver first removes inherited tool settings and applies this
control only to its instrumented Tensile process.

Build the ConSan tools with the primary SDK. The pinned Torch wheel requires
the simulator SDK in its own environment. Set `RJ_CONSAN_TENSILE_PYTHON` and
`RJ_CONSAN_TENSILE_ROCM_ROOT` to that environment's Python and ROCm root.
Run the following from the repository root with the build environment active.

```bash
rocjitsu_rocm_root=$(rocm-sdk path --root)
python -B emulation/rocjitsu/tests/patch/consan/consan_tensile_e2e.py \
  --source emulation/rocjitsu --build emulation/rocjitsu/build \
  --python "${RJ_CONSAN_TENSILE_PYTHON}" --rocm-root "${RJ_CONSAN_TENSILE_ROCM_ROOT}" \
  --readelf "${rocjitsu_rocm_root}/lib/llvm/bin/llvm-readelf" \
  --launcher emulation/rocjitsu/build/tools/rocjitsu/rocjitsu \
  --config emulation/rocjitsu/configs/gfx1250_mi455x.json --require-agent \
  --root emulation/rocjitsu/build/Testing/ConSanTensile \
  --cpu-thread-budget 4 --timeout 60
```

This command runs both baseline and instrumented launches through rocjitsu.
For physical execution, omit `--launcher`, `--config`, and `--require-agent`.
Before importing Torch, the physical case probes for a matching HSA-visible
gfx1250 agent and returns 77 if HSA cannot initialize or a successful search
finds no eligible CPU/GPU pair. If enumeration or a device or ISA query
fails, the probe returns 3 even after finding a matching GPU.
The harness binds the selected GPU UUID before Torch device discovery, so unrelated
GPUs or ordinal masks cannot select another architecture. After a successful
probe, dependency, numerical, capture and replay failures remain failures.

The [CTest registration](../tests/patch/consan/CMakeLists.txt) defines
`ConSanSimTensileE2E.gfx1250.wave32.fp32` and
`ConSanPhysicalTensileE2E.gfx1250.wave32.fp32`. The simulator case requires
its agent and cannot skip. The physical case uses the same `physical-gpu`
label, matching-target resource lock and skip code as other ConSan physical
tests. Both cases require the complete original consumer acceptance checks.
Coverage remains one gfx1250 wave32 FP32 execution-trace profile; FP16,
other targets, and LDS analysis need their own cases.

The corpus workflow provisions an isolated pinned Torch/SDK environment
before full CTest in its ConSan-enabled lanes and uploads Tensile setup and
execution evidence. The [required coverage checks](../tests/code/consan/run_required.py)
require the full simulator case, reject skipped execution, and validate its
physical twin's registration. `ConSanTensileHarness.Guards` remains a separate
dependency-free control for rejecting incomplete evidence; it does not
substitute for running the full consumer.

## Extending ConSan

Preparation uses the shared `Instrumentor` and `TrampolineBuilder` with
separately compiled, reusable HIP probe functions.

DBI owns dispatch entry and terminal placement, operand capture, parallel
argument copies, call envelopes, state preservation, resource growth, and emitted
site attribution. The runtime explicitly supplies the
kernarg wrapper required by the DBI entry prologue. ConSan retains native LDS
qualification, address grouping, observation fields, and diagnosis. Ordering and
loss counters use DBI's explicit memory-backed wave state; their locations stay
in ConSan's existing report rows. No hidden register state carries values from
one probe invocation to the next.

ConSan selects DBI's `DeclaredRegisters` preservation policy. It restores
originally declared GPRs that the probe or call envelope overwrites, including
values liveness marks dead. This gives ConSan a stronger transparency contract
and reduces its dependence on liveness precision. The LDS checks do not
intrinsically require this policy: `LiveRegisters` preserves live values and
can need fewer backups, but changing ConSan's policy would need execution validation of
that narrower contract. Merely preparing a dense input under `LiveRegisters`
does not establish that its instrumented execution is correct.

The conservative choice can require more registers and save/restore
instructions, and larger trampolines can exhaust branch reach sooner. ConSan
currently accepts those costs rather than selecting a different policy when
an input exceeds the resource or branch-distance limits.

The callable path uses register backups instead of introducing a private frame.
It requires each selected kernel to have enumerable register uses, zero VGPR banks at gfx1250
call sites, a bank-preserving probe body, and enough registers for the combined
probe and preservation plan. An input exceeding that plan is rejected during
preparation. Entry stubs and per-site trampolines use SOPP branches, whose
signed 16-bit dword displacement reaches approximately 128 KiB in either
direction. Large original text or dense instrumentation can exceed that reach
even within the input size and instruction budgets; preparation rejects these
inputs before publishing an artifact. Streaming transport, arbitrary placement,
and general MODE save/restore remain outside the current implementation.

Enabling `RJ_BUILD_CONSAN_COMPILER` requires ROCm's `amdclang++` and
`clang-offload-bundler`, including when `BUILD_TESTING=OFF`: CMake compiles the
HIP probe functions and embeds a standalone code object for each supported
target/wave mode. A missing tool is a configuration error. These are build-time
dependencies of preparation; the runtime and analyzer neither build that
catalogue nor require the device compiler.

A new analysis primarily extends **compiler facts/probes and offline diagnosis**
together. Define its question, scope, required evidence, and behavior under loss:

- **Compiler:** select operations and lower probes while preserving guest state
  and executing each original operation once. Reuse rocjitsu's code-object
  parsing, ISA decoders/builders, and ELF rewriting/relocation through the
  [shared DBI machinery](dbi-design.md).
- **Offline analyzer:** qualify the saved evidence and implement checks,
  results, and rendering. Start from the current
  [LDS analyzer](../lib/rocjitsu/src/rocjitsu/code/consan/analysis/lds_race.cpp).
- **Runtime/capture:** reuse artifact matching, launch bindings, owning
  snapshots, and capture writing. Extend these services only when new host
  facts, storage, or lifetimes require it; diagnosis stays offline.

When new evidence is needed, evolve the [saved contract](../lib/rocjitsu/src/rocjitsu/code/consan/contract.h),
codecs, and validators with their producers and consumers. Current input,
contract, and result types are LDS-specific, so a second analysis must adapt
those boundaries together.

Use focused producer/transport, runtime, and analyzer checks, plus the
three-process controls in [consan_e2e.py](../tests/patch/consan/consan_e2e.py), which cover
a finding case and a defined-behavior preservation control. Every admitted
target/wave mode uses the same integration scenarios in the simulator and on
matching physical hardware. Required simulator cases must execute without skips;
physical cases skip when the requested HSA agent is unavailable. Runtime-stage
scenarios remain available without building the analyzer. Keep simulator and
physical-target evidence distinct.

Barrier tests check publication and reuse independently by removing each
barrier and checking the resulting unordered pair. Output preservation alone
does not show that a wait blocked an early consumer, so the
[simulator controls](../tests/patch/consan/bootstrap_sim_test.cpp) also delay the
producer and compare synchronized and unsynchronized execution. Removing only
the prepared guest wait while retaining its callback checks that instrumentation
does not substitute for guest synchronization. These scheduling controls provide
simulator evidence; physical hardware may schedule unsynchronized accesses
differently.

## Fault injection

The independent offline `rj_code_mutate` CLI and its fault-injection library can
remove a qualified complete barrier from an AMDGPU code object. They use
Instrumentor's instruction-replacement path and do not require the ConSan
compiler, runtime, or analyzer. See the [command-line usage](fault-injection.md#command-line-usage)
and [Fault injection](fault-injection.md) for the library interface, current
features, target/wave coverage, and limitations.

Treat the mutant as a new original image: perform a **fresh ConSan prepare**,
then execution/capture → analyze. Do not reuse pristine prepared artifacts or
capture bindings. Drop uses branch-to-NOP trampolines, so emitted ELF file
offsets and CFG block boundaries can differ from the pristine image. Preparation
must discover the mutant's entries and instructions. Preparation may reject a
target or program profile that the mutation library admits.

Fresh preparation currently requires a **single-kernel code object**. A
sibling-preserving multi-kernel mutant cannot use this path. Remaining barriers
must satisfy ConSan's qualified gfx1250 wave32 workgroup-barrier profile; other
barrier forms remain unsupported. The mutant must also satisfy ConSan's other
target, entry, instruction, native-LDS and resource restrictions, enforced by
[input qualification](../lib/rocjitsu/src/rocjitsu/code/patch/consan/input.cpp) and
the [LDS classifier](../lib/rocjitsu/src/rocjitsu/code/patch/consan/lds_race.cpp).
Acyclic trampoline returns can be admitted. Apart from ConSan's qualified
conditional single-block barrier loop, CFG cycles remain rejected. Native LDS
access PCs must increase along each path within an iteration; the qualified
loop uses repeated epochs. Mutation admission and detector admission remain
independent decisions.

For this example, reuse the paths and plugin environment from
[Build and setup](#build-and-setup). Replace `original.hsaco` and `my_kernel`
with a `gfx1250` workload's input and exact entry containing an admitted
complete barrier:

```bash
consan_mutant="$consan_example/mutant.hsaco"
"$consan_build/tools/rj_code_mutate" \
  --input original.hsaco --kernel my_kernel --kind DropBarrier \
  --ordinal 0 --output "$consan_mutant"
export RJ_CONSAN_ARTIFACT_DIR="$consan_example/mutant-artifact"
export RJ_CONSAN_CAPTURE_PATH="$consan_example/mutant-capture.bin"
"$consan_prepare" \
  "$consan_mutant" gfx1250 my_kernel "$RJ_CONSAN_ARTIFACT_DIR" --sampling-preset=max
```

If preparation admits the mutant, continue with [execution and capture](#2-execution-and-capture)
using the workload's launch code to load `consan_mutant` and its matching entry.
Keep the new artifact and capture bindings above, then run the existing
[offline diagnosis](#3-offline-diagnosis) command. The plugin's original image
is now the mutant; it must not bind the pristine image or its prepared artifact.

Mutation success reports emission after input qualification. It establishes
neither execution nor detector qualification: removing a barrier does not prove
that a race occurs, that a particular execution observes it, or that ConSan
reports it. Qualify those stages separately using the normal capture and analysis
workflow.
