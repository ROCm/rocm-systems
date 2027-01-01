# rocjitsu Plugins

Execution plugins that hook into rocjitsu's simulation model. Each plugin
implements the `ExecutionPlugin` interface and receives callbacks for
wavefront dispatches, memory instructions, register reads, barriers, etc.

## Plugins

| Plugin | Location | Description |
|---|---|---|
| `RaceDetectorPlugin` | `race_detector/` | Reports register and LDS hazards with disassembly traces. On gfx1250, `global_max_records` enables global access checks across waves in a dispatch. See [race-detector.md](race-detector.md). |
| `KernelLoggingPlugin` | `logging/` | Logs kernel dispatches and detects MMA instruction usage. |
| `ThroughputPlugin` | `throughput/` | Reports per-dispatch and aggregate wave-instruction MIPS with an exclusive instruction-family breakdown. |
| `InstructionMixPlugin` | `instruction_mix/` | Records which ISA mnemonics a run executed and how often, per dispatch and in aggregate, for instruction-mix and instruction-coverage reporting. |
| `LdsBanksPlugin` | `lds_banks/` | Reports the LDS bank-conflict cycles of each DS instruction on gfx950 and gfx1250, by kernel and PC. See [LDS Banks Plugin](#lds-banks-plugin). |
| `PerfsimPlugin` | `perfsim/` | Adapts gfx1250 execution observations to an external Perfsim backend implementing FFM observer APIs v8 through v13. Built only when explicitly enabled. See the [Perfsim adapter README](../lib/rocjitsu/src/rocjitsu/vm/plugins/perfsim/README.md). |

The race plugin requires ordinary wait checking on every compute unit, with XCNT replay
checking disabled. Set top-level `"wait_checking": "on"` or pass
`--wait-checking=on`. The loader checks the effective settings on each compute
unit, including overrides, and rejects `off` and `all`. [Configuration and launch examples](#examples)

### Observing register wait hazards

An execution plugin can also implement `AmdgpuRegisterHazardObserver`. Set
top-level `wait_checking` to `"on"` when loading such a plugin. The VM checks
that every compute unit enables ordinary wait diagnostics and disables XCNT
replay diagnostics before installing the group.

For each subscribed wave, `onAmdgpuRegisterHazard` receives the producing and
consuming PCs, overlapping registers, lane and byte masks, access direction,
counter and required wait threshold. It identifies a pending memory result or
a source held by GDS or export. Instruction snapshots own the available
encodings. Conditional image feedback is reported when the pipeline knows
which lanes wrote the result, using the original instruction PC. An outstanding
dependency can produce findings at successive accesses until retired, including
after the core reaches its stderr warning limit. The bundled race plugin uses
these findings for register reports. It tracks LDS byte ranges, counter
completion and workgroup synchronization itself.

### Throughput Plugin

The throughput plugin counts one instruction whenever a wavefront reaches the
synchronous before-execute or asynchronous issue hook. Counts are **wave instructions**, not
active-lane operations. It reports one JSON object per completed dispatch and
one aggregate object at shutdown using the `rocjitsu.throughput.v2` JSONL
schema. Each object contains wall time, total wave instructions, MIPS, and an
exclusive breakdown into `scalar`, `vector`, `matrix`, `lds`, `global`,
`control`, and `other`; the family counts always sum to the total. Each family
reports `untimed_instructions` and `execution_timing_valid`. A family containing
untimed async work sets validity to `false` and emits null `execution_seconds`
and `execution_mips`; counts and `dispatch_mips` remain valid. Otherwise it
reports `execution_seconds` measured between this plugin's before- and
after-execute callbacks, `execution_mips` using only that family-local time, and
`dispatch_mips` using the complete dispatch time. Scheduler gaps, dispatch
setup, runtime work, and time spent executing other families are not included
in `execution_seconds`. Program terminators close their interval in the
wave-halt hook because they intentionally have no after-execute callback.
When other execution plugins are enabled, their before/after hooks can fall
inside this interval depending on registration order; run `throughput` alone
when comparing family timing. The timestamps themselves are outside the
measured interval but still add observer overhead to the run.

For a summary record, `wall_seconds` is the inclusive span from the earliest
dispatch begin to the latest dispatch end, including idle gaps between
dispatches. `dispatch_seconds_sum` is the sum of completed dispatch durations.
Dispatches that never reach the execution-end callback are omitted from both
per-dispatch output and the summary.

Memory instructions take precedence over their scalar or vector encoding. The
`lds` and `global` families describe the instruction's pre-routing pipeline tag
or decoded addressing metadata: `lds` covers DS/LDS local-memory instructions, while
`global` covers global, scalar-memory, flat, buffer, typed-buffer, image,
tensor, and scratch instructions. A later shared-aperture FLAT-to-LDS remap is
therefore still reported as `global`. Their `execution_seconds` measure
synchronous instruction execution/address generation, not later routing,
deferred pipeline completion, or stalls charged to wait instructions. Matrix
includes MFMA, SMFMAC, WMMA, and SWMMAC instructions. Control covers branches,
waits, barriers, termination, no-ops, sleeps, and delays, including the LDS-pipe
`ds_nop` and the GWS barrier/semaphore instructions, which move no data.

Classification uses numeric operation identity, instruction flags, and decoded
memory addressing. Addressing metadata covers direct LDS, typed-buffer, image,
tensor, cluster, and scalar-memory instructions even when they do not set the
memory-op flag. Generic FLAT keeps the `global` bucket described above, while
scalar timestamp reads report scalar work. Existing pipeline flags and
memory-issue completion domains provide a final fallback when addressing
metadata is absent. Synthetic instructions must supply the same metadata;
their mnemonic text does not determine their family.

For a machine-readable report:

```json
{
  "plugins": { "throughput": {} },
  "sinks": { "types": ["file"], "dir": "/tmp/rocjitsu-throughput" }
}
```

The report is written to `/tmp/rocjitsu-throughput/throughput.log`.

### Instruction Mix Plugin

The instruction-mix plugin answers "which instructions did this run actually
execute, and how many of each?". It counts one execution whenever a wavefront
reaches the before-execute hook, so counts are executed **wave instructions**,
not active-lane operations — the same convention as the throughput plugin. Both
plugins classify through the shared `plugins/instruction_family.h`, so the two
reports join on mnemonic and agree family for family.

Offloaded instructions are counted too. The plugin opts in to async
instructions and counts an issue notification exactly as it counts a
synchronous execution, because the group ANDs that capability across its
members: a plugin that stayed with the default would switch MMA offload off for
every plugin loaded beside it, so a report meant to describe a run would have
changed how the run executed.

It subscribes to nothing else. Before-execute and async-issue are where the mix
is counted, so the plugin opts out of after-execute, memory-instruction
routing, and the scalar- and vector-register callbacks, none of which it reads.
These are ORed across the group, so a plugin that does want them still gets
them -- throughput keeps after-execute for its timing. Declining them matters
when instruction-mix runs alone: the register hooks in particular keep
`ComputeUnit::observes_register_access_` enabled, which puts an ownership check
and a callback dispatch on every register access.

It emits one JSON object per line using the `rocjitsu.instruction_mix.v1`
schema: one `"record":"dispatch"` object per completed dispatch and one
`"record":"summary"` object at shutdown. Each carries `wave_instructions`,
`unique_mnemonics`, a per-family breakdown (`scalar`, `vector`, `matrix`,
`lds`, `global`, `control`, `other` — the same exclusive families the
throughput plugin uses), and a `mnemonics` object mapping each executed
mnemonic to its execution count, the
encoding format id and opcode of its first sighting, its encoding size in
bytes, its family, and the first dispatch that reached it. Mnemonics are
emitted in sorted order so two runs of the same workload produce
byte-comparable output.

Two mnemonics need care when joining the report against an ISA inventory. A
VOPD instruction reports its *pair*, not either operation: the generated CDNA5
`Vopd` constructor joins the two slot names with `" :: "`, so a record key looks
like `v_dual_add_f32 :: v_dual_mov_b32`. An exact-name
lookup matches neither half and silently loses both. Split on `" :: "` and look
the two slot operations up separately — while still counting the record as the
one wave instruction it is, since the pair issues together.

A mnemonic absent from the summary was not executed — provided the summary says
`"complete": true`. The summary also carries `dispatches` (how many reached
execution-end) and `incomplete_dispatches` (how many were still in flight when
the run stopped, as a bounded run via `rj_vm_request_exit` leaves them). An
unfinished dispatch still contributes its mnemonics to the summary's union, but
gets no `"record":"dispatch"` line, because its per-dispatch totals are not
final. When `incomplete_dispatches` is non-zero the summary is a subset:
wavefronts that reached neither halt nor cancellation keep their counts in
wavefront-local state that the plugin cannot reach at shutdown, so absence no
longer proves non-execution.

Turning coverage into a *percentage* needs a denominator the plugin
deliberately does not supply: it observes decoded instructions, not the target
that produced them, so it reports no architecture name. The harness that chose
the config knows the architecture and joins the report against the
per-architecture instruction set.

```json
{
  "plugins": { "instruction-mix": {} },
  "sinks": { "types": ["file"], "dir": "/tmp/rocjitsu-instruction-mix" }
}
```

The report is written to `/tmp/rocjitsu-instruction-mix/instruction-mix.log`.

Note on mnemonic storage: `Instruction::mnemonic()` is documented as pointing to
static storage, but the generated FLAT encoding on every architecture and VOPD
on gfx11/gfx12 and CDNA5 point it at a per-instruction `std::string` member
instead. The returned `std::string_view` therefore does not outlive the
instruction, and this plugin copies each mnemonic on first sight rather than
storing the view. A plugin that keys a long-lived map on the view will read
freed memory;
`InstructionMixPluginTest.OwnsMnemonicStorageWhenTheSourceIsNotStatic` pins the
behaviour. See [Retaining instruction information](#retaining-instruction-information)
for the other borrowed parts of an `Instruction`.

### LDS Banks Plugin

The plugin supports gfx950 and gfx1250 only; use a configuration such as
`configs/gfx950_mi350x.json` or `configs/gfx1250_mi455x.json`. On any other
target, such as gfx942 or gfx1251, it writes no records; it logs one warning,
at the first such dispatch. Tensor DMA instructions, which write most of the
LDS data in many gfx1250 GEMM kernels, have no bank model: the plugin counts
them per PC and marks them `unmodelled`.

The LDS banks plugin applies the bank model of a dispatch's code target to
every DS instruction that addresses LDS in dispatches of gfx950 and gfx1250
code objects, and reports the cycles each instruction spends at the LDS beyond
a conflict-free access. Dispatches of other code objects, gfx1251 included, are
not observed; neither are FLAT instructions that access LDS. Each lane is
costed on the bytes transferred for it within the workgroup's LDS allocation. On gfx950, and for atomics on gfx1250, a lane's whole request is
transferred or nothing; on gfx1250 a load transfers whole elements of up to 4
bytes and a store whole bytes. A lane that transfers nothing is not costed, and
its instruction still counts as an issue.

A dispatch's code target comes from the `target` entry of the configuration's
`vm` section, or, without that entry, from the ISA family's default target.
CDNA 5 defaults to gfx1250; CDNA 4 has no default, so a configuration without
the entry, such as `gfx950_mi350x.json`, leaves the code target of a dispatch
of a gfx950 code object invalid. The plugin treats a dispatch with an invalid
code target and a `KernelDispatchInfo::isa_family` (the ISA family of the
compute units that run it) of CDNA 4 as gfx950, the only CDNA 4 target. It does
not observe a dispatch with an invalid code target and an `isa_family` of
CDNA 5.

Both targets have 64 banks of 4 bytes. An opcode's conflict period P, in
dwords, determines its banks: dword d falls in bank d mod P. An instruction issues its lanes in phases. A
phase accesses at most one dword per bank per cycle. It therefore takes as many
cycles as the largest number of distinct dwords that fall in one bank. Lanes
that access the same dword receive it by broadcast, without conflict. A
dual-address instruction (`ds_read2*` and `ds_write2*` on gfx950,
`ds_load_2addr*` and `ds_store_2addr*` on gfx1250) issues each address set as a
separate pass, so lanes that collide only across the two sets do not conflict.

On gfx950 a phase function of the lane index assigns each lane of the wave64 to
a phase. `bitN` is bit N of the lane index; two lanes share a phase when their
tuples are equal.

| Opcode | Conflict period (dwords) | Phases | Lanes per phase | Phase function |
|---|---:|---:|---:|---|
| `ds_read_b32` | 32 | 2 | 32 | `bit5` |
| `ds_read_b64` | 64 | 2 | 32 | `bit5` |
| `ds_read_b64_tr_b16` | 64 | 2 | 32 | `bit5` |
| `ds_read_b96` | 32 | 8 | 8 | `(bit5, bit4 ^ bit2, bit3)` |
| `ds_read_b128` | 64 | 4 | 16 | `(bit5, bit4 ^ bit3 ^ bit2)` |
| `ds_write_b32` | 32 | 2 | 32 | `bit5` |
| `ds_write_b64` | 32 | 4 | 16 | `(bit5, bit4)` |
| `ds_write_b96` | 32 | 8 | 8 | `(bit5, bit4, bit3)` |
| `ds_write_b128` | 32 | 8 | 8 | `(bit5, bit4, bit3)` |
| `ds_read_u8` | 32 | 2 | 32 | `bit5` |
| `ds_read_i8` | 32 | 2 | 32 | `bit5` |
| `ds_read_u16` | 32 | 2 | 32 | `bit5` |
| `ds_read_i16` | 32 | 2 | 32 | `bit5` |
| `ds_write_b8` | 32 | 2 | 32 | `bit5` |
| `ds_write_b16` | 32 | 2 | 32 | `bit5` |
| `ds_read2_b32` | 32 | 2 | 32 | `bit5` |
| `ds_read2_b64` | 32 | 4 | 16 | `(bit5, bit4)` |
| `ds_read2st64_b32` | 32 | 2 | 32 | `bit5` |
| `ds_read2st64_b64` | 32 | 4 | 16 | `(bit5, bit4)` |
| `ds_write2_b32` | 32 | 2 | 32 | `bit5` |
| `ds_write2_b64` | 32 | 4 | 16 | `(bit5, bit4)` |
| `ds_write2st64_b32` | 32 | 2 | 32 | `bit5` |
| `ds_write2st64_b64` | 32 | 4 | 16 | `(bit5, bit4)` |

On gfx1250 each phase is a run of consecutive lanes of the wave32, and the
conflict period is 64 dwords. For loads and stores (`ds_load_b*`, `ds_load_u*`,
`ds_load_i*`, `ds_store_b*`), the number of lanes per phase depends on the
request size and on the largest power of two, up to 16, that divides the
address of every active lane:

| Request (bits) | Access | Alignment (bytes) | Lanes per phase |
|---:|---|---:|---:|
| 128 | load | 16 | 16 |
| | store | 16 | 16 |
| | load | 8 | 16 |
| | load | 4 | 8 |
| | store | 4 | 8 |
| | load | 2 | 2 |
| | load | 1 | 2 |
| 96 | load | 16 | 16 |
| | store | 16 | 16 |
| | load | 8 | 32 |
| | store | 8 | 8 |
| | load | 4 | 32 |
| | store | 4 | 8 |
| | load | 1 | 2 |
| 64 | load | 8 | 32 |
| | store | 8 | 32 |
| | load | 4 | 16 |
| | store | 4 | 16 |
| | load | 2 | 4 |
| | load | 1 | 4 |
| 32 | load | 4 | 32 |
| | store | 4 | 32 |
| | load | 2 | 8 |
| | load | 1 | 8 |
| 16 | load | 2 | 32 |
| | store | 2 | 32 |
| | load | 1 | 8 |
| 8 | load | 1 | 32 |
| | store | 1 | 32 |

A 96-bit load at 4- or 8-byte alignment accesses one dword of every lane per
cycle, in three phases of 32 lanes.

The transposing loads, the dual-address opcodes and the atomics have these
phases:

| Opcode | Alignment (bytes) | Lanes per phase |
|---|---:|---:|
| `ds_load_tr16_b128` | 16 | 16 |
| | 8 | 16 |
| | 4 | 8 |
| `ds_load_tr8_b64` | 8 | 32 |
| | 4 | 16 |
| `ds_load_2addr_b32` | 4 | 32 per address set |
| `ds_load_2addr_b64` | 8 | 32 per address set |
| `ds_load_2addr_stride64_b32` | 4 | 32 per address set |
| `ds_load_2addr_stride64_b64` | 8 | 32 per address set |
| `ds_store_2addr_b32` | 4 | 32 per address set |
| `ds_store_2addr_b64` | 8 | 32 per address set |
| `ds_store_2addr_stride64_b32` | 4 | 32 per address set |
| `ds_store_2addr_stride64_b64` | 8 | 32 per address set |
| `ds_add_u32` | 4 | 32 |
| `ds_add_rtn_u32` | 4 | 32 |
| `ds_max_u32` | 4 | 32 |
| `ds_add_f32` | 4 | 16 |
| `ds_cmpstore_b32` | 4 | 16 |
| `ds_add_u64` | 8 | 16 |
| `ds_add_rtn_u64` | 8 | 16 |

The packed 16-bit atomics `ds_pk_add_f16` and `ds_pk_add_bf16` have no phases.
They process one lane at an even dword and one at an odd dword per cycle,
whichever banks the dwords fall in. With M the larger of the number of active
lanes at even dwords and the number at odd dwords, an instruction takes M
cycles for M of 10 or more, and max(6, M + 1) cycles below that.

#### Measurements

Every row of the three tables was measured. Both targets were measured with
the same lane-pair layout: two lanes on distinct dwords of one bank, and every
other lane on one shared address in other banks, for every pair of lanes at 32
and at 64 dwords apart. On gfx950 the phases and periods come from the
`SQ_LDS_BANK_CONFLICT` counter, read with `rocprofv3` for one wave64 workgroup
per dispatch. The counter is nonzero exactly for the pairs that share a phase,
and also at 32 dwords apart when the period is 32.
[HipKittens](https://arxiv.org/abs/2511.08083) (Appendix D.2, Table 5) found the
phases of `ds_read_b64`, `ds_read_b96`, `ds_read_b128` and `ds_write_b64` on
MI355X with a lane-pair search; its phases and bank counts agree with the table.

On gfx1250 the per-instruction cost was timed with `s_get_shader_cycles_u64`
around 256 copies of one DS instruction in each of 16 wave32s. In the lane-pair
layout, a pair that shares a phase adds one cycle per instruction. The atomics
and the 8- and 16-bit stores issue at 6 cycles per instruction, which hides one
extra cycle, so their phases were measured with a second layout: lanes 0 to
H - 1 access distinct dwords of one bank, and the other lanes access
conflict-free banks. The cost is then H plus one cycle for each phase that
holds none of lanes 0 to H - 1, which gives the phase size. Opcodes with phases
of 32, 16 and 8 lanes in the lane-pair layout calibrate this layout.

The packed 16-bit atomics take 16 cycles per instruction when every lane
accesses its own bank. Their cost was timed over 96 layouts that vary the
number of lanes at even and odd dwords, the banks within each parity, the
active lanes and the bank count. In every layout whose lanes access distinct
dwords, the rule for packed 16-bit atomics gives the measured cycles to within
0.5 cycle. Lanes of `ds_add_u32` or `ds_add_f32` that access one dword
serialize: m such lanes take 6m cycles. The model omits this cost and marks
every atomic with several lanes on one dword `unmodelled`.

A request that no row covers takes the phases of a measured request and is
marked `inferred`:

- on gfx950, an opcode missing from the table takes the row of the opcode with
  the same direction and request size;
- on gfx1250, a store at an alignment that the table lists for loads only takes
  the load's phases;
- on gfx1250, a dual-address opcode below its natural alignment takes the
  phases of a load or store of its size at that alignment;
- on gfx1250, a transposing load below 4-byte alignment takes the phases of a
  load of its size at that alignment;
- on gfx1250, an atomic missing from the table takes 32 lanes per phase if its
  decoded operation is a 32-bit integer operation other than compare-swap, and
  16 otherwise; a packed 16-bit atomic other than `ds_pk_add_f16` and
  `ds_pk_add_bf16` follows their rule;
- on gfx1250, a load or store of which the LDS transfers only part is costed
  on the bytes it transfers.

#### Output

Global and buffer loads that write LDS, stores that read LDS, and tensor DMA
instructions (`tensor_load_to_lds`, `tensor_store_from_lds`) have no bank
model; the plugin counts their issues per PC and marks them `unmodelled`.
`ds_append` and `ds_consume`, which perform one read-modify-write of a counter
for the whole wave, count as DS issues without a cost and are marked
`unmodelled` as well. The plugin emits one JSON object per line using the
`rocjitsu.lds_banks.v1` schema: one `"record":"dispatch"` object per dispatch,
followed by one `"record":"pc"` object per instruction of the dispatched kernel
that accesses LDS, sorted by extra cycles. Only the dispatch record carries
`kernel_name` and `kernel_symbol`.

A `"record":"dispatch"` object carries `complete`, which is false for a
dispatch that had not finished at shutdown: a running dispatch (its totals omit
the waves still running), a dispatch waiting to start, or a dispatch whose queue
was cancelled.
It also carries the dispatch's DS `issues`, `cycles`
(the modelled cost), `ideal_cycles` (the cost of the same dwords without
conflicts), `extra_cycles` (their difference) and `conflicted_issues`. A
`"record":"pc"` object carries the instruction's `pc`, its `offset` from the
kernel symbol, its `mnemonic`, the same totals, the `inferred`, `misaligned` and
`unmodelled` flags, `ds`, which is true for a DS instruction, whose issues
count in the dispatch's `issues`, and `worst`: the phase with the most extra cycles over all
issues, the bank in that phase with the most distinct dwords (`residue`), and up
to 8 of that bank's lanes with their offsets into the workgroup's LDS
allocation. The phases of the second address set of a two-address instruction, such as
`ds_read2_b32` or `ds_load_2addr_b32`, are numbered after those of the first. On gfx1250, `ds_pk_add_f16` and `ds_pk_add_bf16` have no phases:
`phase` is 0, `residue` is the parity of the dwords with more active lanes (0
even, 1 odd), and the lanes are up to 8 lanes at dwords of that parity; the
extra cycles come from the imbalance between even and odd dwords, whatever
their banks. `offset` is negative, such as `-0x40`, for an instruction placed
before the kernel symbol, such as one in a device function. Adding `offset` to
the kernel symbol's address in `llvm-objdump -d` output of the code object
locates the instruction, including in a kernel that preloads kernel arguments,
whose waves start 256 bytes past the symbol.
`misaligned` (gfx950 only) marks an instruction in which a lane's address is
not a multiple of its request size, or of 4 for a 96-bit request.

To enable the plugin, add these entries to a complete configuration, such as
`configs/gfx1250_mi455x.json`:

```json
{
  "plugins": { "lds-banks": {} },
  "sinks": { "types": ["file"], "dir": "/tmp/rocjitsu-lds-banks" }
}
```

The report is then written to `/tmp/rocjitsu-lds-banks/lds-banks.log`. Create
the directory before the run; if it does not exist, the report goes to standard
error.

### Kernel Logging Plugin

The logging plugin records kernel dispatch metadata and detects MMA
(matrix multiply-accumulate) instruction usage:

- **Kernel dispatches**: entry PC, grid dimensions, workgroup dimensions,
  register counts, and kernel name (when available from the code object).
- **MMA detection**: reports the first MFMA or WMMA instruction seen in
  each dispatch.

### Perfsim compatibility plugin

The optional Linux-only Perfsim adapter loads a separately built Perfsim backend at
runtime. rocjitsu does not build, link, vendor, or install Perfsim and does not
write a persistent Perfsim trace; Perfsim continues to own its `GPUCSIM_*`
configuration and reports. See the [Perfsim adapter README](../lib/rocjitsu/src/rocjitsu/vm/plugins/perfsim/README.md)
for the runtime-first setup, independent build boundary, compatibility
requirements, limitations, and validation procedure.

## Enabling plugins

Plugins are compiled into standalone shared objects named
`librocjitsu_plugin_<name>.so` and discovered at runtime through the
standard dynamic-linker search path (`librocjitsu_plugin_*.so` are
installed next to the interposer, and the launcher adds that directory to
`LD_LIBRARY_PATH`).

A plugin is enabled by listing it in the `plugins` section of the
rocjitsu config file. The key is the plugin name (the `<name>` in
`librocjitsu_plugin_<name>.so`) and the value is a JSON object with the
plugin's configuration:

```json
{
  "wait_checking": "on",
  "plugins": {
    "race": {},
    "logging": {},
    "throughput": {}
  }
}
```

Plugin loading is best-effort by default: an unavailable or invalid entry is
logged and skipped. Set the optional top-level `"require_all_plugins": true`
when every configured plugin is required; startup then fails if any entry
cannot be loaded. With strict loading, `plugins` must be an object when present,
though omitting it is valid and creates an empty plugin group.

The default bundled plugins are `race` (`RaceDetectorPlugin`), `logging`
(`KernelLoggingPlugin`), `throughput` (`ThroughputPlugin`), and
`instruction-mix` (`InstructionMixPlugin`). `perfsim` (`PerfsimPlugin`) is
available only in builds configured with `ROCJITSU_ENABLE_PERFSIM_PLUGIN=ON`.

### Enabling plugins from the rocjitsu CLI

When launching a workload through rocjitsu, plugins can be selected on the
command line with `--plugin <name>` instead of editing a config file. The flag
is repeatable and merges with any plugins the selected profile or config already
enables:

```bash
# Enable the race detector and the kernel logger for a single run.
rocjitsu --wait-checking=on --plugin race --plugin logging -- ./my_app

# Add a plugin while keeping the selected profile.
rocjitsu --profile mi350x --wait-checking=on --plugin race -- ./my_app
```

Each `--plugin` requires that plugin to load for this launch. If the selected
profile or config already has an entry for that plugin, the existing plugin
configuration is preserved; schema defaults are used only when `--plugin` adds a
plugin that was absent from the config. Required plugins from the selected
profile stay required; unrelated configured plugins remain best-effort when
`require_all_plugins` is false. Plugins that take required arguments, or runs
that need custom sink settings, are configured through a profile or an explicit
`--config <file>`.

### Plugin loader boundary

Plugins are repository-owned components built and shipped with rocjitsu. The
loader boundary does not provide compatibility or versioning for independently
built plugins; the host and plugins must always be rebuilt together.

Each plugin `.so` exports three `extern "C"` functions:

- `const PluginMetadata *rocjitsu_plugin_metadata()` — returns a pointer
  to static metadata: `name` and a `config_schema` JSON string.
- `PluginHandle rocjitsu_plugin_create(const char *config_json)` —
  constructs the plugin from its resolved JSON configuration string and
  returns an opaque handle.
- `void rocjitsu_plugin_destroy(PluginHandle handle)` — destroys an
  instance previously returned by `rocjitsu_plugin_create`.

Allocation and deallocation stay on the plugin side of the boundary: the
host destroys each instance through the plugin's own
`rocjitsu_plugin_destroy` export. Use the `ROCJITSU_DEFINE_PLUGIN` macro
from `plugin_exports.h` to emit all three functions. The host validates the
required exports.

### Config schema

The `config_schema` string describes the accepted config keys. Each key
maps to an object with a `type` (`string`, `number`, `boolean`, or `object`), an
optional `description`, an optional `default`, and an optional boolean
`optional`. A missing key with a `default` receives that value, including when
`optional` is also `true`. A missing key with `optional: true` and no default
remains absent. All other keys are required. Example:

```json
{
  "argname": { "type": "string", "description": "does something important", "default": "defaultvalue" },
  "requiredarg": { "type": "number" },
  "optionalarg": { "type": "boolean", "optional": true }
}
```

The loader validates supplied values first, applies defaults to missing keys,
omits missing optional keys, checks for required keys, and passes the resolved
JSON object to `rocjitsu_plugin_create`.
For `object` values the loader checks the outer type, and the plugin validates
the contents.

## Plugin output

Plugins write reports and logs through a configurable sink system rather than
directly to stderr.
This makes output testable and redirectable.

### Sink configuration

Sinks are configured from an optional top-level `sinks` object in the
rocjitsu config (the same file that lists the `plugins`). There are no
sink-related environment variables.

| Key | Default | Description |
|---|---|---|
| `types` | `["stderr"]` | Array of sink types: `stderr`, `stdout`, `file` |
| `dir` | *(none)* | Directory for file sinks. Required when `file` is in `types` |

When `file` is in `types`, each plugin writes to
`<dir>/<plugin_name>.log`. Plugin names are fixed:
`race` for `RaceDetectorPlugin`, `logging` for `KernelLoggingPlugin`,
`throughput` for `ThroughputPlugin`, `instruction-mix` for
`InstructionMixPlugin`, and `perfsim` for adapter diagnostics. Perfsim's
own report remains controlled by its `GPUCSIM_*` configuration.

### Examples

Interactive use — output goes to stderr (the default):

```json
{ "wait_checking": "on", "plugins": { "race": {} } }
```

```bash
rocjitsu --config my_config.json --wait-checking=on -- ./my_app
```

Save race reports to files (for test harnesses):

```json
{
  "wait_checking": "on",
  "plugins": { "race": {} },
  "sinks": { "types": ["file"], "dir": "/tmp/output" }
}
```

```bash
rocjitsu --config my_config.json -- ./my_app
# Race reports are in /tmp/output/race.log
```

Send output to both stderr and a file simultaneously:

```json
{
  "wait_checking": "on",
  "plugins": { "race": {} },
  "sinks": { "types": ["stderr", "file"], "dir": "/tmp/output" }
}
```

> Note: plugins can also be selected on the rocjitsu command line with
> `rocjitsu --plugin <name> -- ./app` (see "Enabling plugins from the rocjitsu
> CLI" above). Sink selection is still driven entirely by the config file
> shown here.

### Writing a plugin that uses sinks

Plugins inherit a sink from `ExecutionPlugin`. Use `sink().write(msg)`
for all output instead of `fprintf(stderr, ...)` or `std::cerr`:

```cpp
class MyPlugin : public ExecutionPlugin {
public:
  explicit MyPlugin(const char *config_json) : ExecutionPlugin("myplugin") {
    (void)config_json;
  }

  void onAmdgpuDispatchPacketProcessed(const KernelDispatchInfo &info) override {
    sink().write(std::format("[myplugin] dispatch {}\n", info.dispatch_id));
  }
};
```

The sink is assigned by the `ExecutionPluginGroup` when the plugin is
added. Writes through sinks assigned by one group are serialized at the
group's fanout boundary, including writes from asynchronous plugin workers.
If no group configures a sink, the default is stderr.

`KernelDispatchInfo` reports the effective LDS allocation in
`lds_size_bytes`, the descriptor-selected `wave_size`, the configured
execution `code_target`, the ISA family (`isa_family`) of the compute units,
the workgroup-cluster dimensions, and both the kernel's `code_entry_pc`, where
its symbol is, and the `entry_pc` its waves start at. The code target
describes the simulator ISA selected for execution; it is not source-code-object
or translation provenance.

## How it works

The `ExecutionPlugin` interface (`execution_plugin.h`) defines hooks
that the compute unit and command processor call during execution.
Multiple plugins can be active simultaneously via `ExecutionPluginGroup`.

### VGPR observation precision

`onAmdgpuWriteVgprLanes` observes instruction-level VGPR destinations rather
than VM/runtime storage writes. Reads and writes carry the architectural lane
and byte masks for masked, sub-dword, and multi-register operands. Internal
storage operations used to preserve unaffected register state do not produce
additional architectural callbacks.

Asynchronous memory operations are modeled separately. The core memory-wait scoreboard
records their register dependencies when they are issued. A later completion
updates storage without emitting the same instruction-level write again.
Synchronization retires the corresponding outstanding operations using the
counter family captured at issue. This distinguishes legacy combined
`vmcnt`/`lgkmcnt` waits from split `loadcnt`, `storecnt`, `dscnt`, and `kmcnt`
waits on newer targets.

### Scalar register identity

`onAmdgpuReadScalarRegister` and `onAmdgpuWriteScalarRegister` carry a
`RegisterRef` whose class and index identify the architectural register. This
keeps plugins independent of encoded selector values and of the simulator's
physical storage layout. In particular, ordinary SGPRs and wave-private TTMPs
have distinct identities even though both can appear in scalar operand fields.

The older `onAmdgpuReadSgpr` hook continues to expose physical SGPR indices for
compatibility. New consumers that need architectural identity should use the
typed scalar-register hooks. Scalar writes have only the typed callback.

### Named barrier thresholds

A plugin can implement `AmdgpuNamedBarrierThresholdObserver` to observe the
threshold separately from the signal count. `onAmdgpuNamedBarrierThreshold`
reports an absolute assignment by INIT or SIGNAL, a decrement by LEAVE, or a
LEAVE at zero. The hook runs before the same instruction can signal or
complete a round. An INIT or SIGNAL preserving the current threshold needs
no threshold callback.

### Dispatch threading

Callback policy is derived from the plugins contained by an
`ExecutionPluginGroup`. An empty group returns before dispatch or locking. The
group divides hooks by frequency and synchronization cost:

- Lifecycle, dispatch, workgroup, wavefront, and barrier-completion callbacks
  (`onAmdgpuBarrierResolved` and `onAmdgpuBarrierRoundCompleted`) are
  infrequent. The group takes one recursive mutex before iterating its plugins,
  so two infrequent callbacks cannot overlap across simulation partitions. With
  the default hot-hook policy, an infrequent callback can still overlap a
  high-frequency callback. Recursive acquisition lets a callback synchronously
  read registers and fire register-observation hooks without deadlocking.
- The barrier callbacks for threshold changes, signals, state reads and waits
  (`onAmdgpuNamedBarrierThreshold`, `onAmdgpuBarrierSignaled`,
  `onAmdgpuBarrierStateRead` and `onAmdgpuBarrierWaitPassed`) fire as
  instructions execute. Like the high-frequency callbacks below, they take
  the mutex only when a plugin
  requires serial hot hooks, and otherwise can run concurrently across
  simulation partitions, with each other and with every other callback. A
  plugin that shares state between them and the completion callbacks must
  synchronize it or require serial hot hooks.
- Instruction before/after, memory-routing, tensor-DMA issue, tensor-DMA
  memory, and register-access callbacks are high-frequency and run concurrently
  with both other high-frequency callbacks and infrequent callbacks by default.
  Each callback is scoped to a wavefront below the simulation's shader-engine
  partition granularity. During the before-instruction callback, a memory
  instruction exposes its decoded wait-counter obligations and completion-order
  metadata through `amdgpu_memory_issue_info()`, before address or store-data
  operands are read. This metadata describes operations routed through the
  scalar, vector, and local memory pipelines; it is not a complete inventory of
  non-memory events, such as messages and timestamp queries, that hardware wait
  counters may also track.

A plugin whose high-frequency callbacks reach shared mutable state may override
`requires_serial_hot_hooks()` to return `true`. The group samples that stable
policy once when the plugin is added and then takes the same group mutex around
every high-frequency callback, serializing it with the infrequent callbacks
without a per-instruction scan of the plugin list. Plugins that protect their
own shared state should retain the parallel default.

Plugins can opt out of individual high-frequency hooks by overriding
`observes_before_execute_instruction()`,
`observes_after_execute_instruction()`,
`observes_async_instruction_issued()`,
`observes_memory_instruction_routing()`, `observes_vgpr_reads()`,
`observes_vgpr_writes()`, `observes_sgpr_reads()`,
`observes_scalar_register_writes()`, `observes_memory_routing()`,
`observes_tensor_dma_memory_access()`, `observes_tensor_dma_issue()`, or
`observes_lds_barrier_arrival()`. The group samples these stable flags when the plugin is added and avoids both
fanout and upstream observation work when no contained plugin consumes a hook.

An after-execute observer can also return an instruction flag mask from
`after_execute_instruction_flags()`. Matching is per plugin, and the default
keeps all after-execute callbacks, including instructions without flags.
`Wavefront::request_plugin_after_execute()` bypasses the flag masks for the
current instruction, without bypassing the plugin or wave subscriptions.

For finer-grained selection, `observes_hot_hooks_for_wavefront(wf)` controls
all high-frequency callbacks for one wavefront. After every plugin's
`onAmdgpuWavefrontDispatched()` callback completes, the group samples and caches
that predicate on the wavefront until halt or cancellation, including rollback
before a retry in the same slot. Reentrant hooks during dispatch, halt or
cancellation, hooks without a wavefront, and hooks on a resident wave after live
plugin-group replacement use the current group's live predicate instead. The predicate
must therefore be lock-free, thread-safe, and stable for the subscribed portion
of a wavefront incarnation, ending at its matching halt or cancellation.
Lifecycle, dispatch, workgroup, wavefront, and barrier callbacks are not filtered
by this predicate.

Live replacement refreshes subscriptions for resident waves, but does not
replay their dispatch callbacks or migrate or clear their wave-local plugin
state. A newly attached stateful plugin therefore has no dispatch-initialized
state for those waves, while a replacement that reuses a plugin slot can see
state left by the previous plugin. Stateful plugin groups should be replaced at
a quiescent boundary unless they explicitly tolerate both cases.

### Observing memory accesses

`onAmdgpuRouteMemoryInstruction` fires before routing decides anything: the
instruction still carries the address space it decoded as and the addresses it
computed. Once routing has settled, plugins can observe either the issue for
dependency tracking or the full memory traffic:

- Implement `AmdgpuRoutedMemoryIssueObserver` to get the route, requesting lanes,
  and LDS bounds. Use the borrowed instruction to read its effective operands
  and counter plan. This callback does not require a traffic observation.
- Subscribe to `onAmdgpuMemoryAccessRouted` to get a `MemoryAccessObservation`
  with effective addresses and traffic details such as image taps and original
  FLAT addresses.

The observation's scalar `wait_counter` field identifies the counter for that route. Mixed FLAT
requests retain their VMEM counter in this field. For the full set of issued
counters, use `onAmdgpuMemoryAccessRouted(access, inst, wf)`. For generic FLAT,
`inst.data_as<VectorMemState>()->routed_issue_info->counter_obligations()` includes
both VMEM and LDS on RDNA1–4 and CDNA5, even for uniform or empty requests.
On CDNA1–4 both obligations are present when EXEC is nonzero. With empty
EXEC the simulator currently models no FLAT issue on these targets.

When at least one FLAT lane requests memory and all requests use the shared
aperture, routing selects the LDS pipeline and sets
`normalized_to_local` to `true`. This flag describes the
uniform local route, not whether addresses were normalized.

Mixed FLAT requests retain `MemoryRoute::GLOBAL`. The global pipeline separates the lanes by backing store, completing
retryable global/scratch work before accessing LDS. These
observations have `normalized_to_local == false`. On both routes, `addresses`
reports effective ordinary LDS addresses, which can still be outside the backing, and
`pre_routing_addresses` preserves the original aperture addresses. Normalizing
shared lanes during routing gives execution and observers the same addresses.
CDNA5 DDS lanes are identified separately. Their reported values also include
LDS-base arithmetic, but identify neither a DDS backing location nor a valid
LDS allocation address. Requesting DDS lanes emit a warning naming the instruction
and PC, then fault before any memory effects because DDS backing is unimplemented.
On other architectures the shared aperture remains LDS; out-of-backing accesses
read zero and discard writes.

For ordinary FLAT LDS requests, routing captures the exclusive workgroup limit
`lds_base + lds_size` at issue and reuses it on retry. The observation reports
this limit clamped to the backing size in `flat_local_allocation_end`.
RDNA4 wraps the LDS offset to 17 bits before adding the workgroup base.
RDNA1 through RDNA3.5 reject the entire lane transfer if any element crosses
the workgroup limit. Other targets retain complete elements that fit, including
individual DWORDs of a multiword transfer. An atomic requires its whole element.
`flat_local_oob_lane_mask` identifies fully rejected requests. Rejected reads
return zero and rejected writes are dropped. `request_lane_mask` includes
requests that reach the bounds check, even when they transfer zero bytes.

For CDNA2 DS and ordinary FLAT LDS, `lds_allocation` reports the workgroup
range intersected with the backing. For FLAT, start with
`flat_local_lane_mask & ~flat_local_oob_lane_mask`. For CDNA2 DS, start with
`request_lane_mask`. Apply `lds_allocation->retained_bytes()` to each selected
lane and address set to recover the transferred byte intervals. Equal-offset
CDNA2 DS pairs report a single access.

BUFFER_STORE_LDS_DWORD reports the issue-time LDS source addresses in
`lds_source_addresses` and the global destinations in `addresses`. The same
request mask and allocation checks select which source DWORDs were read.

Observers must inspect `flat_local_lane_mask` and `flat_dds_lane_mask` to account
for LDS and DDS lanes; choosing a backing store
from `route` alone misses the shared-aperture portion of a mixed request.

`decoded_space` preserves the instruction's original address-space family
independently of its effective `route`, so explicit SCRATCH remains distinct
from a FLAT access that resolves to scratch or LDS. When routing changes an
address, `pre_routing_addresses` contains the original per-lane span and
`addresses` contains the effective span. The former is empty when no address
changed; when present, both spans have `wavefront_size` entries and only lanes
in `valid_lane_mask` are meaningful.

Building the observation is real work on the per-instruction path, so it is
skipped unless a plugin subscribed to the wave or a clocked driver asks for it.
A plugin that overrides
`onAmdgpuMemoryAccessRouted` must also override `observes_memory_routing()` to
return `true`; the group samples this policy when each plugin is added, and its
conservative default is `false`. Overriding the hook alone is silent — the
plugin simply never sees an access.

The routed-memory callback has a source-compatible overload chain. Existing
plugins may override the observation-only
`onAmdgpuMemoryAccessRouted(access)` form. Plugins that need wave-local state may
instead override `onAmdgpuMemoryAccessRouted(access, wf)`, avoiding a shared
identity lookup. Plugins that also need the decoded instruction may override
the context-preserving `onAmdgpuMemoryAccessRouted(access, inst, wf)` form.
rocjitsu calls the most specific form; its defaults forward through the
wavefront-aware form to the observation-only form. The borrowed instruction and
wavefront already reflect the selected route and are valid only during the
callback.

A plugin can also implement `AmdgpuMemoryCancellationObserver` to roll back an
individual routed issue. The group calls `onAmdgpuMemoryAccessCancelled(inst, wf)`
only when the plugin observes either routed-memory hook and subscribes to hot
hooks for that wavefront. The instruction and wavefront are borrowed for the
callback, which runs before the pipeline deletes the instruction. When an entire
wave is cancelled, release its outstanding issues in `onAmdgpuWavefrontCancelled`
instead of expecting individual issue callbacks.

Plugins with dispatch-wide state can implement `AmdgpuDispatchCancellationObserver`.
`onAmdgpuDispatchCancelled(dispatch_id)` covers queue cancellation, including
dispatches that never placed a wave. Each XCD can discard its share, so
cleanup must tolerate repeated callbacks and let live waves on other XCDs
finish using their state. A retryable placement rollback cancels only the
waves in that placement. Successful dispatches use `onAmdgpuDispatchExecutionEnd`.

Mixed FLAT requests can reach the global pipeline and fault before touching
LDS. Plugins that track actual LDS accesses can implement
`AmdgpuMixedFlatLdsObserver`. With routing and wave hot hooks enabled,
`onAmdgpuMixedFlatLdsAccess(inst, wf)` runs after the global lanes succeed
and immediately before the shared lanes access LDS.

The observation's spans borrow execution-owned storage and are valid only for
the duration of the callback. A plugin that keeps one must copy them.

Tensor DMA transfers execute directly rather than through the ordinary memory
routing path. `onAmdgpuTensorDmaMemoryAccess` reports them separately after the
instruction and any descriptor-requested atomic-barrier arrival return normally.
Its `addresses` member is a callback-lifetime `TensorDmaAddressView` over the
in-bounds global element bases whose requests were attempted, in execution order
with duplicates preserved. Empty and fully masked transfers produce no callback,
so a callback's transfer fields always come from a validated descriptor. `pc` is
the tensor instruction's PC, also when a deferred transfer completes after the
wavefront has moved past the instruction. Consumers must opt in through
`observes_tensor_dma_memory_access()`. A consumer that retains addresses must
use `size()` to budget and allocate the event, then call `copy_to()` during the
callback; a failed copy means the observation is malformed and must be rejected.
Tensor-DMA observers that need wave-local state may override
`onAmdgpuTensorDmaMemoryAccess(access, wf)`; its default forwards to the
observation-only overload.

`onAmdgpuTensorDmaIssued(issue, wf)` is the tensor DMA counterpart of
`onAmdgpuMemoryAccessRouted`. It fires once for every tensor DMA instruction, in
the issuing wavefront's instruction step, after the descriptor is read and,
unless it is NULL, validated. That includes an instruction that moves no data:
a NOP tile (`tile_dim0 = 0`), a gather with no valid indices or a store whose
tile lies wholly outside the tensor still completes on TENSORcnt, and the
emulator also counts a NULL descriptor (`count = 0`) on TENSORcnt, an assumption
since hardware behavior for that encoding is not established. A transfer that
waits for memory is reported when it issues and not again when it resumes. When
the hook fires, a store has already sampled its LDS source bytes, so changing
LDS in the callback does not change what the store writes to global memory; no
global request has been made and a load has written no LDS. Its `lds_ranges`
member is a callback-lifetime span of the LDS byte runs the transfer will write
(loads) or read (stores), with adjacent elements merged and padding bytes
excluded. Bytes outside the wave's LDS allocation are not transferred and are
omitted, so a range can end mid-element when an element straddles the end of
the allocation; consumers must treat ranges as byte ranges, not as whole
elements. A load covers every element of its tile, zero-filling those outside
the tensor; a store covers only in-bounds elements. Empty `lds_ranges` mean
only that the transfer touches no LDS payload bytes, not that it makes no global
accesses: for a tile wholly past the allocation, a load still reads its
in-bounds tensor elements from global memory and can fault there, and a store
still writes zeros to its global destination. Consumers must opt in through
`observes_tensor_dma_issue()`.

`onAmdgpuLdsBarrierArrived(arrival, wf)` fires for each arrival at an LDS
barrier cell, a 64-bit LDS word holding a pending count and a phase (CDNA5 ISA
11.2.2), after the cell has been updated. The observation gives the source of
the arrival, the cell's LDS address, its contents before and after, and whether
the arrival rolled the pending count under, which changes the phase.
`ds_atomic_barrier_arrive_rtn_b64` and `ds_atomic_async_barrier_arrive_b64`
report one arrival per active lane whose address is in range, each at that
lane's address, in the simulator's lane order, within the issuing wavefront's
instruction step and after `onAmdgpuMemoryAccessRouted`; with EXEC zero they
report nothing. `ds_atomic_barrier_arrive_rtn_b64` with an update value of zero
reads the cell without arriving, and is reported with `old_state` equal to
`new_state`. A tensor DMA instruction whose descriptor requests an arrival
reports one, after `onAmdgpuTensorDmaIssued` and after the transfer has written
LDS, with `wf` the wavefront that issued it; it ignores EXEC (CDNA5 ISA
10.11.1), and reports nothing only for a NULL descriptor. A transfer that
waits for memory arrives when it resumes, outside any instruction step of its
wavefront and before that wavefront issues another instruction. Consumers must
opt in through `observes_lds_barrier_arrival()`.

SGPR owner resolution is skipped when no contained plugin observes scalar
register reads. Plugins that consume neither `onAmdgpuReadScalarRegister` nor
`onAmdgpuReadSgpr` should override
`observes_sgpr_reads()` to return `false`. The group samples this policy when
each plugin is added. Its conservative default is `true`, so existing plugins
continue receiving SGPR read callbacks unless they explicitly opt out.

Pass the complete sink configuration to the group constructor and add plugins
before publishing the group to simulation components. `add()` is not
thread-safe, and the group must remain immutable while callbacks may dispatch
concurrently.

### Retaining instruction information

The `Instruction` passed to instruction and memory hooks is borrowed and is
valid only during the callback. So are the views it returns: `raw_encoding()`
points to encoding words owned by the decoder or the instruction, and
`mnemonic()` can view a member of the instruction (see the note on mnemonic
storage above). Copy anything you keep before the callback returns.
`Instruction::disassemble()` is different: it formats a new `std::string` on
each call, and the caller owns the result, so a plugin may keep it.

Formatting text for every executed instruction is expensive when little of it
is ever printed. A plugin that needs text only when it reports something can
instead copy the instruction's PC and encoding as it executes, and disassemble
the copy when the report is written. Validate the encoding before copying it:
`raw_encoding()` is null when the instruction has no encoding, and the copy
needs `size()` to be a positive multiple of four bytes that fits the buffer.
The CU normally fetches four words starting at the PC. GFX10 MIMG with
NSA=3 uses a fifth word. The fetch-aware hook receives all five for that
instruction. The example stores up to five words, as the race detector does,
and rejects invalid sizes at capture. Perfsim's FFM event format has its own
four-word encoding limit.

```cpp
// Set for each wave in onAmdgpuWavefrontDispatched() with wf.set_plugin_state().
struct LastInstruction : WavefrontState {
  uint64_t pc = 0;
  std::array<uint32_t, 5> words{};
  size_t word_count = 0; // Zero until the wave executes an instruction.
};

void onAmdgpuBeforeExecuteInstruction(uint64_t pc, const Instruction &inst,
                                      amdgpu::Wavefront &wf) override {
  auto &last = *static_cast<LastInstruction *>(wf.plugin_state(slot_index()));
  const int bytes = inst.size();
  if (!inst.raw_encoding() || bytes <= 0 || bytes % sizeof(uint32_t) != 0 ||
      static_cast<size_t>(bytes) > sizeof(last.words)) {
    if (!wf.instruction_execution_failed())
      wf.report_instruction_execution_error(
          amdgpu::InstructionExecutionError::PluginFailure, "instruction has no valid encoding");
    return;
  }
  last.pc = pc;
  last.word_count = bytes / sizeof(uint32_t);
  std::copy_n(inst.raw_encoding(), last.word_count, last.words.begin());
}

// Later, when a report about this wave needs text:
if (last.word_count != 0) {
  util::FailureOr<std::string> text = wf.disassemble_instruction(
      std::span(last.words).first(last.word_count), last.pc);
  if (text.failed()) {
    if (!wf.instruction_execution_failed())
      wf.report_instruction_execution_error(
          amdgpu::InstructionExecutionError::PluginFailure, "cannot disassemble instruction");
    return;
  }
  // Use text.value().
}
```

`Wavefront::disassemble_instruction` decodes the copy with the wave's CU target
decoder, so a standalone plugin module can use it without linking the
simulator. Call it on the CU execution thread, for example from one of that
wave's synchronous hooks. It returns `FailureOr<std::string>` and emits a diagnostic
through the optional `DiagnosticEmitter` if the encoding is empty, truncated, or
cannot be decoded. Because the text comes from the copied bytes,
it describes the instruction that executed even if the code was later
overwritten or unmapped. The race detector formats its instruction traces this
way.

Plugin callbacks, policy queries, constructors, destructors, and output sinks must
not throw. This is a semantic contract; callback signatures do not require
`noexcept`. From synchronous instruction hooks, report expected instruction or
reporting failures through
`Wavefront::report_instruction_execution_error()` and preserve any error already
recorded on the wave. Every accepted asynchronous instruction must still receive
its normal completion accounting before cancellation or shutdown.

`onAmdgpuWavefrontHalted` is a terminal notification. The wave's instruction-error
state is discarded when this hook returns. Use `sink().write()` to report problems
from this hook.

## Adding a new plugin

1. Implement `ExecutionPlugin` in a new subdirectory. The plugin class can
   provide a `const char *config_json` constructor, or a default constructor and
   `util::Result initialize(const char *, util::DiagnosticEmitter)`.
   The export macro uses the `const char *` constructor when available; it uses
   the checked initializer only when that constructor is absent. A constructor
   taking `const char * = nullptr` still takes precedence, so remove it when
   migrating to the checked form. If initialization fails, the factory logs
   `create failed: <diagnostic>`, destroys the candidate, and returns a null handle.
2. Add a `plugin_export.cpp` that calls
   `ROCJITSU_DEFINE_PLUGIN(MyPlugin, "myname", schema)`.
3. In `CMakeLists.txt`, add the object library and a
   `rj_add_plugin_so(myname <object_lib> <export_src>)` call so it builds
   `librocjitsu_plugin_myname.so`.
4. Use `sink().write()` for all output — never write to stderr directly.
5. Audit shared mutable state reached by high-frequency hooks against both
   high-frequency and infrequent callbacks. Override
   `requires_serial_hot_hooks()` when that state cannot be protected within the
   plugin.
6. Override the per-hook `observes_*()` methods for the high-frequency hooks the
   plugin consumes. Use `observes_hot_hooks_for_wavefront()` when subscription
   also depends on the dispatched wavefront; keep that predicate lock-free,
   thread-safe, and stable after dispatch. A consumer of
   `onAmdgpuMemoryAccessRouted`, `onAmdgpuTensorDmaMemoryAccess`,
   `onAmdgpuTensorDmaIssued`, or `onAmdgpuLdsBarrierArrived` must explicitly
   return `true` from the corresponding interest method because those
   conservative defaults are `false`.
7. Enable it by adding `"myname": { ... }` to the `plugins` section of
   the config file.
8. Return `true` from `supports_async_instructions()` only when the plugin accepts
   issuer-thread issue notifications and concurrent same-wave helper register
   hooks. Keep the default `false` for ordered event state or complete
   architectural snapshots. One non-opted-in plugin disables async execution
   for the entire group.
9. Copy any instruction data that the plugin keeps beyond a callback; see
   [Retaining instruction information](#retaining-instruction-information).

## Asynchronous arithmetic

Plugins default to synchronous execution. `supports_async_instructions()` opts
into `onAmdgpuAsyncInstructionIssued`, replacing the ordinary before/after
pair for offloaded instructions. The group samples this capability on `add()`;
all contained plugins must opt in.

The notification runs on the issuer after a helper accepts the instruction;
helper register hooks may already have run. Issue callbacks may read metadata,
not register values: even a source can alias a destination being written.
Callbacks must not retain instruction or wave references. There is no completion
notification. Holding the callback mutex does not provide a complete
architectural snapshot.

Plugins that need to report instruction failures from register hooks must keep
`supports_async_instructions()` false. Helper register hooks can run while the
issuer clears the same wave's instruction error field for its next instruction;
neither reading nor writing that field from a helper is safe. Issuer-thread issue
callbacks may report failures. The CU checks the retained error after the full
issue callback fanout and drains accepted jobs before cancelling the wave.

Throughput, instruction mix, and kernel logging support this contract. The
[simulator race detector](race-detector.md) uses synchronous instruction hooks
to record the wave's trace and maintain its LDS and wait-counter history.
Plugins and the host
must be rebuilt together, as for other execution-plugin interface changes.

Sampler instructions, regardless of filter mode, report one `onAmdgpuMemoryAccessRouted` callback per
instruction. Samples with a prepared footprint use `image_sample_footprints`
and leave `addresses` empty. A null resource or unbacked sampler completes as
an empty request: the callback carries the ordinary per-lane `addresses` span,
an empty footprint span and a zero `request_lane_mask`. Its counter obligation
still identifies the sampled request on targets with SAMPLECNT. Each footprint has
`wavefront_size` entries and its lane mask is a subset of `request_lane_mask`.
Border-only and zero-weight taps remain present with those lanes cleared.
`bytes_per_lane()` is the size of one texel per footprint, including gather
instructions that return four selected components. Consumers must visit every
footprint without counting another issued instruction or wait-counter event.
