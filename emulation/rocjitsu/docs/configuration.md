# Configuration

rocjitsu behavior is configured declaratively in JSON. Simulator configs
specify the component hierarchy, link connectivity, and simulation parameters;
DBT guest configs select the guest and host targets and execution backend.

## Config version

Every simulator and DBT guest JSON config must include a top-level integer
`config_version`. This also applies to a separate simulator file referenced by
`dbt_guest.simulator_config`.

The value must match the config version reported by the rocjitsu build you run.
Check it with `rocjitsu --version` or read `config_version` from
`rocjitsu backends --json`. The current config version is `1`.

The version identifies the JSON format and its defaults independently of the
rocjitsu build number. Increment it when removing a setting or changing its
meaning or default. To update an unversioned file, review its settings and
defaults against the current presets before adding the version.

## Simulator configs

Pre-built simulator configs are in `configs/`:

| File | Description |
|---|---|
| `gfx90a_mi210_kmd.json` | Single CDNA2 GPU (daemon/KFD mode) |
| `gfx942_cdna3.json` | Single CDNA3 GPU (standalone simulation) |
| `gfx942_cdna3_kmd.json` | Single CDNA3 GPU (daemon/KFD mode) |
| `gfx950_mi350x.json` | Single CDNA4 GPU (standalone simulation) |
| `gfx950_mi350x_kmd.json` | Single CDNA4 GPU (daemon/KFD mode) |
| `gfx950_mi350x_kmd_2gpu.json` | Two CDNA4 GPUs (multi-GPU daemon mode) |
| `gfx1250_mi455x.json` | Single CDNA5 GPU (standalone or PCI/VFIO simulation) |
| `gfx1250_mi455x_4gpu_scaleup.json` | Four local CDNA5 GPUs with ScaleUp routes |
| `gfx1250_mi455x_kmd_4gpu.json` | Four MI455X GPUs (multi-GPU daemon mode) |
| `gfx1250_mi455x_kmd_2node_net.json` | Schematic two-node, one-GPU-per-node RCCL NET fixture |
| `gfx1250_mi455x_kmd_4node_2gpu_if.json` | Four-node, two-GPU-per-node mixed P2P/NET fixture; see the [same-host RCCL gate](same-host-pod-rccl-gate.md#run-this-gate) |
| `gfx1251_synthetic.json` | Minimal synthetic gfx1251 topology for functional simulation; not a product model |
| `gfx1010_rx5700xt.json` | Radeon RX 5700 XT (RDNA1), 40 active compute units |
| `gfx1030_rx6800xt.json` | Radeon RX 6800 XT (RDNA2), 72 active compute units |
| `gfx1100_w7900.json` | Single RDNA3 GPU (standalone simulation) |
| `gfx1151_8060s.json` | Single Radeon 8060S with 40 compute units (standalone simulation) |
| `gfx1201_r9700.json` | Single RDNA4 GPU (standalone simulation) |

For scripts that used the retired `gfx950_mi355x*.json` files, use the corresponding `gfx950_mi350x*.json` paths. All three configurations describe the MI350X (PCI device ID `0x75a0`).

Existing HIP test builds can retain the retired single-GPU path in `CMakeCache.txt`.
Reconfigure with `-U RJ_HIP_TEST_CONFIG` to restore the MI350X default if that
entry points to a retired file.

`system.coherence_domains` describes GPU membership for inventory and
validation. Changing that grouping does not grant peer-memory access or change
runtime cache maintenance, which is assembled per SoC from the modeled routes.

### PCI/VFIO guest compatibility

The gfx1250 PCI profile intentionally advertises no UVD, VCN, or JPEG hardware.
Compute-only guests therefore require an AMDGPU kernel containing commit
`4e07da515d1c` (`drm/amdgpu: enumerate UMSCH HW IP`) or an equivalent backport.
That change makes multimedia discovery accept a device with no VCN instance.
rocjitsu does not emulate a placeholder media block, and adding one would expand
the device contract beyond the compute functionality modeled here.

The generic `scripts/run-vfio-guest.py` launcher requires externally prepared
guest kernel and initramfs artifacts. See
[QEMU VFIO-user compute](qemu-vfio.md) for the supported guest contract, the
complete launch command, GEMM qualification criteria, and troubleshooting.

For a two-node launch recipe with reference and NET-channel checks, see
[Two-node RCCL NET smoke](rccl-scaleout.md). That gfx1250 daemon control is
currently unqualified. A manifest's network or local fabric edges describe
reachability; they do not grant peer memory access. Legacy replicated-GPU
configs retain their XGMI links, hive ID, and XGMI SDMA count for
compatibility. An explicit manifest suppresses that XGMI discovery metadata
even when its local ScaleUp or Infinity Fabric routes execute through the
VM-owned `PeerMemoryFabric`. Those routes model local effects behind the stock
driver's uncached PCIe peer BAR mappings.

Explicit manifests omit KFD peer links by default. libhsakmt adds every
GPU link to the target list for `hsaKmtMapMemoryToGPU`, even when the
link disables general peer DMA. Leaving the links out keeps an ordinary
cacheable VRAM allocation mapped only to its owner.

For clients that need an SDMA engine recommendation, such as Iris with
XIO, set `"advertise_sdma_peer_links": true` inside `system`. This applies
in functional daemon mode when each local GPU has ordinary SDMA engines
and every pair has a direct, unambiguous Infinity Fabric route. KFD then
reports noncoherent PCIe peer links recommending engine 1, or engine 0
when it is the only engine. The link flags disable general peer DMA and
atomics, so ROCr omits these links when reporting peer access to HIP.

With discovery enabled, the first multi-GPU map of a fresh, writable,
uncached, daemon-backed VRAM allocation can share its backing directly.
This lets libhsakmt map a device-side queue buffer to its discovered
peers. For local cacheable VRAM, use `hsaKmtMapMemoryToGPUNodes` with the
owner alone. A default map can fail because a peer needs an explicitly
shared allocation.

Legacy single-GPU drivers claim any render minor even when their config
advertises a different one. Manifest drivers select only their configured
render minors. The daemon handshake carries this policy to remote clients, so
an unmatched manifest render node can never be claimed as a synthetic GPU.

## DBT guest configs

The checked-in [DBT guest-mode](rocjitsu_dbt_guest.md) configs cover hardware
and simulated host execution:

| File | Description |
|---|---|
| `guest_gfx950_on_gfx942.json` | CDNA4 guest on a CDNA3 hardware host |
| `guest_gfx950_on_simulated_gfx942.json` | CDNA4 guest on a simulated CDNA3 host |
| `guest_gfx950_on_gfx1201.json` | CDNA4 guest on an RDNA4 hardware host |

## JSON structure

The remaining sections describe simulator topology configs.

```json
{
  "config_version": 1,
  "max_ticks": 100000,
  "cpu_dispatch_threads": 1,
  "exec_mode": "functional",
  "vm": { "arch": "cdna4" },
  "topology": {
    "root": {
      "name": "soc", "type": "soc",
      "children": [
        { "name": "vram", "type": "gpu_memory" },
        { "name": "xcd[0:8]", "type": "xcd", "children": [...] }
      ]
    },
    "links": [
      {
        "pattern": "xcd[i].se[j].cu[k].req -> xcd[i].l2.cpl_[j*9+k]",
        "for_ranges": [
          { "var_name": "i", "start": 0, "end": 8 },
          { "var_name": "j", "start": 0, "end": 4 },
          { "var_name": "k", "start": 0, "end": 9 }
        ],
        "latency": 1, "weight": 10
      }
    ]
  }
}
```

The example above is intentionally minimal.

### Top-level fields

| Field | Type | Description |
|---|---|---|
| `agent_name` | string | Optional name for the stored Mirage agent. Defaults to the selected config's filename stem. |
| `profile_aliases` | string array | Optional alternate names for this GPU's builtin Mirage profile. |
| `max_ticks` | int | Finite tick horizon (0 = unlimited). A finite run also stops if an active primary has no queued work before the limit. |
| `num_threads` | int | Simdojo engine partitions (one per XCD when partitioned). Omit for the default. |
| `cpu_dispatch_threads` | int | Inclusive functional dispatch width per SoC. Omitted/0 selects a preferred allocation; 1 forces serial dispatch. Clamped to the shared SoC pool capacity. |
| `cpu_thread_budget` | int | Automatic selection ceiling. Omitted/0 uses CPU affinity and the target allocation table; a positive value overrides the budget. |
| `async_helper_threads` | int | Shared MMA helpers per VM. Omitted/-1 selects the table; 0 disables; explicit values are 0–128. |
| `arithmetic` | object | CPU arithmetic policy; see [CPU arithmetic policy](#cpu-arithmetic-policy). |
| `wait_checking` | string | Override wait diagnostics on every CU: `on`, `off`, or `all`. Omission preserves per-CU settings and defaults. |
| `thread_allocations` | array | Preferred `num_threads` / `cpu_dispatch_threads` / `async_helper_threads` triples, selected by total execution-thread cost. |
| `exec_mode` | string | Execution mode. Use `"clocked"` for clocked execution; `"functional"` is the default/fallback. |
| `vm.arch` | string | ISA architecture family: `cdna3`, `cdna4`, `cdna5`, etc. |
| `vm.target` | string | Optional concrete GPU target, such as `gfx1250` or `gfx1251`. |

`vm.target` selects target-specific instruction legality and behavior within an
ISA architecture family. When it is present, it must belong to `vm.arch`. If
both the target binding and `vm.gpu.device.gfx_target_version` provide nonzero
packed versions, they must match. CDNA5 currently defaults an omitted target to
`gfx1250` for compatibility; new configs for an architecture with multiple
concrete targets should specify the target explicitly.

`exec_mode` is matched literally: only the exact string `"clocked"` selects
clocked mode. If the field is omitted, set to `"functional"`, or given any
other value, the simulator runs in functional mode.

### Simulation threading

`num_threads` controls Simdojo engine partitions and their worker threads.
The value is clamped to the number of XCDs visible to the VM. With
`num_threads: 1`, all XCDs stay in one engine partition. With
`num_threads: 4` on the 8-XCD CDNA4 configs, whole XCD subtrees are assigned
round-robin to four partitions; with `num_threads: 8`, each XCD gets its own
partition. A single XCD is never split across partitions.

**Default.** Functional mode chooses an allocation from the target config's
`thread_allocations` table. The pure `resolve_execution_threads()` function
selects the largest effective allocation fitting the budget, after applying
explicit knob overrides and topology limits. A budget between table entries
uses the lower entry; it does not create workers merely to exhaust the budget.
Later entries break ties. The automatic total budget is CPU affinity, with a
minimum of one; the target table sets the preferred allocation ceiling. A
positive `cpu_thread_budget` overrides the budget. A config without a table
uses serial defaults for unspecified knobs. Clocked mode uses only engines,
capped automatically at 32, by affinity/budget and by XCD count.

The VFIO-user server (`--vfio-socket`) keeps every local GPU in one engine
partition, so it runs one engine thread whatever `num_threads` resolves to. A
server presenting one function applies the resolved `cpu_dispatch_threads` to
its GPU, lowered to the compute-unit count of its widest command processor: the
one engine partition runs one command processor's batch at a time, so a wider
pool would hold workers no batch could reach. The width can therefore be below
what launch mode or the thread budget table shows for the same config. A server presenting several functions leaves
every GPU at serial dispatch whatever the config resolves to, and logs a
warning when the config sets a width above one. Functions served as a group
copy guest memory through the serialized transport rather than through mapped
windows. Dispatch workers have been measured only behind a single function,
where they made memory-bound kernels several times slower for as long as memory
access was serialized.

Explicit engine, dispatch and helper values take precedence and may exceed the
automatic ceiling. Engines are clamped to aggregate XCD count. Each SoC's pool
width is bounded by one plus the sum of CUs-1 across nonempty XCDs; individual
submissions use at most their active CU count. This is the maximum concurrent
capacity; fewer engine partitions may leave workers idle. No workload inspection
is involved.

Two separate contracts constrain consumers, and only the first is about the
config file.

**Stepping requires a single partition.** `rj_vm_step()` and
`SimulationEngine::step()` both reject a multi-partition engine. Either pin
`"num_threads": 1` in the config, or set `loaded.engine_config.num_threads = 1`
on the `LoadedConfig` after `load_config()` returns and before constructing the
engine — the loader resolves the default, it does not enforce it.

**A multi-partition engine needs a partition policy.** Code that builds an
engine by hand must call `partition_topology_by_xcds()` after `set_root()` and
before `create()`, or `create()` returns failure and emits "multi-threaded
SimulationEngine requires an explicit topology partition policy" through its
`emit_error` parameter. Omitting the emitter discards the diagnostic.
`rj_vm_create()` already does this, so this only affects direct
`SimulationEngine` users.

For multi-GPU VMs, both the default and the clamp use the aggregate XCD count
across all SoCs. Partition assignment follows one global XCD ordering across
the SoCs and is deliberately locality-agnostic. For example, two 8-XCD GPUs
permit up to 16 partitions, while `num_threads: 4` assigns XCDs from both GPUs
to each partition.

`gfx950_mi350x_kmd_2gpu.json`, `gfx1250_mi455x_kmd_4gpu.json`,
`gfx1250_mi455x_kmd_2node_net.json`, `gfx1250_mi455x_4gpu_scaleup.json`, and
`gfx1250_mi455x_kmd_4node_2gpu_if.json` are the shipped multi-GPU KMD and
scale-up fixture configs that pin `num_threads: 1`. Any multi-partition setting
on the 2-GPU MI350X config hangs RCCL collectives (`AllReduce`, `Broadcast`,
`AllGather`, `ReduceScatter`) with the engine workers spinning and the simulation
making no progress; point-to-point `SendRecv` is unaffected. The hang predates
the default and reproduces with as few as two partitions. The other configs keep
the pin for the same reason, though the hang has only been characterised on the
2-GPU config. Remove the pins once it is fixed.

Raising `num_threads` only pays off if the work reaches more than one XCD, which
is decided by `AqlQueueConfig::xcd_fanout` rather than by how the queue was created (see
*Queue ownership and XCD fan-out* in `vm-design.md`). KFD sets the flag for
supported AQL compute queues, and a test can opt in when it registers a queue
directly; a queue without the flag keeps its whole grid on its owning XCD and
leaves the other partitions idle no matter how `num_threads` is set.

Setting the flag is not a guarantee that every partition gets work. The grid is
split in dispatch chunks, and a chunk is a whole cluster for a clustered
dispatch and a single workgroup otherwise, so what has to reach the XCD count is
the chunk count rather than the workgroup count: 16 workgroups in two
eight-workgroup clusters are two chunks, and on an eight-XCD SoC six XCDs take
an empty share and run nothing. Fan-out also reaches only the XCDs of the SoC
that owns the queue -- so in the two-GPU example above, one dispatch occupies at
most the partitions covering its own GPU.

#### Thread accounting and preferred allocations

For E engine threads, per-SoC inclusive dispatch widths D and H shared MMA
helpers, the retained execution allocation is **E + sum(D - 1) + H**. Each XCD submission runs on its
engine caller and can share the SoC's D-1 persistent workers. Callers progress
concurrently and join only their own submission. Runtime, doorbell and daemon
threads are outside this execution budget.

The multi-XCD single-GPU presets use these synchronous engine/dispatch pairs (H=0).

| Budget | gfx942 E/D | gfx950 E/D | gfx1250 E/D |
|---:|---:|---:|---:|
| 1 | 1/1 | 1/1 | 1/1 |
| 2 | 1/2 | 1/2 | 1/2 |
| 4 | 2/3 | 2/3 | 1/4 |
| 8 | 2/7 | 2/7 | 2/7 |
| 16 | 8/9 | 8/9 | 8/9 |
| 24 | 8/17 | 8/17 | 8/17 |
| 32 | 8/25 | 8/25 | 8/25 |
| 40 | 8/25 | 8/25 | 8/33 |
| 48 | 8/41 | 8/41 | 8/41 |
| 56 | 8/41 | 8/41 | 8/49 |
| 64 and above | 8/41 | 8/41 | 8/57 |

The highest entries use eight engines. gfx942 and gfx950 add 40 shared CU
dispatch workers, and gfx1250 adds 56. All matrix handlers execute on the
issuing thread. See the
[async MMA thread policy](async-instructions.md#thread-policy).

Desktop and MI210 presets use one engine, so their dispatch width equals the
retained thread count. Their granules are 1, 2, 4, 8, 16 and 24 threads.
MI210 and R9700 also have a 32-thread granule. A budget of 12 selects the
eight-thread row.

Print allocations for any target without constructing a simulated GPU:

```sh
rocjitsu --config configs/gfx950_mi350x.json --thread-budget-table
```

The configured row reflects the file's budget and current affinity. Remaining
rows show explicit budget ceilings while retaining the file's knob overrides.
`rocjitsu --cpu-thread-budget N` (or `--cpu-thread-budget=N`) replaces JSON
`cpu_thread_budget` for that invocation, including the Configured row of
`--thread-budget-table`. The named file is never rewritten: the launcher copies
it to `effective_config.json` in the invocation's runtime directory, applies the
budget there, and launches from the copy, which is removed with the rest of that
directory. The flag is refused with `--attach`, which joins a daemon that has
already built its machine, and with a config whose `dbt_guest.simulator_config`
names a separate host config — the budget belongs in that file instead. The total
column reports actual allocation, which may be below the ceiling or above it when
explicitly overridden.

For multiple GPUs, selection counts every retained dispatch pool, so the same
pair costs more than on a single GPU. Useful parallelism depends on work reaching
those GPUs/XCDs and enough runnable CUs being available. Multi-GPU presets pin
both `num_threads: 1` and `cpu_dispatch_threads: 1` for RCCL: multiple engine
partitions hang, and extra dispatch workers slow the measured small collectives.
Increasing the budget alone retains these serial defaults.

Set `cpu_dispatch_threads: 0` to opt into the parallel granules below, or set a
positive dispatch width explicitly. The engine stays at one unless overridden.
A VFIO-user server presenting these GPUs as several functions does not apply
either choice and dispatches serially.

| Budget | MI355X, 2 GPUs E/D | Retained threads | MI455X, 4 GPUs E/D | Retained threads |
|---:|---:|---:|---:|---:|
| 1 | 1/1 | 1 | 1/1 | 1 |
| 2 | 1/1 | 1 | 1/1 | 1 |
| 4 | 1/2 | 3 | 1/1 | 1 |
| 8 | 1/4 | 7 | 1/2 | 5 |
| 16 | 1/8 | 15 | 1/4 | 13 |
| 24 | 1/12 | 23 | 1/6 | 21 |
| 32 | 1/16 | 31 | 1/8 | 29 |

D is inclusive dispatch width per GPU. The one engine submits synchronously,
so these retained pools do not imply simultaneous execution on every GPU.
Dispatch workers can accelerate compute batches. The E=1 pin addresses the
documented RCCL hang; the D=1 default preserves small-collective performance.

Mirage embeds the tables in its rocjitsu backend at build time and
selects them by the agent's GPU target and GPU count. The hardware agent format carries no
host scheduling policy. Unknown targets use the serial fallback. For multiple
GPUs, it uses the matching native preset when available. Other GPU counts
convert each single-GPU granule's budget B to E=1, D=1+floor((B-1)/GPUs) and H=0,
then leave selection to rocjitsu. The starting budgets come from the
single-GPU tables above.
Its multi-GPU configurations default to E=1/D=1/H=0 for the same reasons. A positive
engine override can change that pin;
`num_threads: 0` retains it. Profile options may override `cpu_thread_budget`,
`num_threads`, `cpu_dispatch_threads` and `async_helper_threads`. A supplied
config file is used verbatim. The runtime preserves explicit helper requests for checkpoints and selects
zero effective helpers while all matrix handlers run synchronously.
Checkpoints retain the configured requests and tables, including custom tables,
so restore re-evaluates that policy for the receiving process's affinity. They
preserve the user's configuration, rather than an exact host allocation or a
reference to a runtime preset that may change. Updating a runtime therefore does
not replace a checkpoint's custom policy with new builtin tuning.

**Migration.** New functional JSON configurations without a table use serial
values for automatic knobs. Previously, automatic engine sizing followed the
XCD count and explicit `cpu_dispatch_threads: 0` selected a host-wide dispatch
budget. Add a `thread_allocations` table or positive knob overrides to enable
parallel execution. Shipped presets already encode their preferred tables.
Legacy checkpoints with explicit zero dispatch and no allocation metadata retain
the old dispatch-only host sizing, including when saved again. An absent legacy
dispatch field remains serial; a present empty allocation table uses the new
serial fallback.


### Topology

Components are defined hierarchically under `topology.root`. Range
expansion (`xcd[0:8]`) creates multiple instances. Links connect
component ports using pattern expressions with loop variables.

Under a `shader_engine`, use `compute_unit` children directly or declare
workgroup processors (`wgp`). Each WGP holds one or two CUs. The following
engine has four CUs in two pairs.

```json
{
  "name": "se0", "type": "shader_engine",
  "children": [{
    "name": "wgp[0:2]", "type": "wgp",
    "children": [{"name": "cu[0:2]", "type": "compute_unit"}]
  }]
}
```

CU numbering, thread allocation and dispatch follow declaration order within
each engine. Sibling CUs in an explicit pair share WGP-mode LDS. A singleton
never pairs with a CU outside its group. Pairing of direct CUs restarts at
each advertised shader-array boundary. RDNA queue masks must preserve each
pair. Clearing all bits in the active CU range pauses the queue. On a device
with pairs, a nonzero active mask must enable at least one pair. The mask
cannot select trailing CUs skipped by the pairwise traversal, even when
it also enables a pair.
An invalid selection leaves the previous mask in effect.
WGP-mode dispatch assigns work only to XCDs where an enabled pair has enough
shared LDS and one of its CUs can hold all the waves of a workgroup.
If a declared group contradicts the WGP identifiers implied by device geometry,
the loader warns and leaves the shader-array width unknown for HW_ID reads.
The SPI still uses the advertised width when pairing direct CUs.
Checkpoints currently require flat CU declarations and built-in component
types. Linking a provider still allows saving a topology that uses only
built-in types.

Use `topology.overrides` to change a setting for every component of one
type, including those created by ranges. Each entry has string fields
`type`, `key` and `value`. The last entry for a given type and key wins.
Top-level `wait_checking` and `arithmetic` policies are applied last.
For one launch, `--component-config compute_unit:gws_wait_limit=1000`
appends an override to the effective configuration and leaves the original
file untouched. An absent type, a type with no instances after range expansion,
or an unsupported setting fails validation. Explicit CU wait and arithmetic
policies must be valid even if another setting overrides them.

An executable or shared library can supply additional component types by
linking one implementation of `config::linked_topology_provider()` from
`rocjitsu/config/topology_provider.h` into the image. Its immutable factory
descriptors must have static lifetime and unique names distinct from built-in
types. The normal build links an empty provider. A WGP factory declares its
membership, returns an empty `WorkgroupProcessor` subclass, and can specialize
CU construction and resource validation. The loader handles placement and
wiring. An optional provider callback checks relationships after the tree is
built. During validation, CUs and caches are placeholders and the callback
must avoid execution side effects. Use `TopologyContext::is_compute_unit`
and `TopologyContext::has_l2_cache` to check declarations during both
validation and construction. Type selection and factory calls occur during
setup.

An optional `drain` callback runs once on the frontend before it asks
the engine to stop on orderly shutdown. Local HIP, daemon and VFIO-user
launches support this callback even when statistics are disabled. Use it
to finish publishing results of completed work. Ignore unrelated topologies,
synchronize with producers and bound any wait. An explicit exit request
or daemon error bypasses the callback, including during later cleanup.

#### Exploring provisional resource limits

The [synthetic provider test](../tests/topology_provider_test.cpp) models
an open design question about wave capacity. Its `test_group` WGP accepts
a configurable `max_wave_slots` and uses the built-in CU implementation.
The baseline requests four slots per CU and sets the group's limit to four.
Changing the request alone to eight fails validation. Adding the following
two entries to `topology.overrides` lets the same executable evaluate a
second design with eight slots per CU.

```json
[
  {"type":"compute_unit", "key":"num_wf_slots", "value":"8"},
  {"type":"test_group", "key":"max_wave_slots", "value":"8"}
]
```

The test loads both configurations in one process and verifies the selected
limits. Run it with `ctest -R '^TopologyProvider\.'` from the build directory.
Only the test executable includes `test_group`.

For early experiments, start with a supported ISA target and put provisional
dimensions in configuration. Record each assumption and its source alongside
the model, and retain the effective configuration and source revision with
measurements. Keep the model-specific constraints in the WGP subclass.
Changing a resource limit does not add instructions or establish that the
target implements a future ISA. When behavior changes, add a separate
implementation for that behavior and test it against the baseline.

#### Hardware identifiers

gfx1250 `WAVE_HW_ID1.WGP_ID` reads require a shader-array width
(`vm.gpu.device.num_cu_per_sh`) of 1–16. Every shader engine, including groups
with direct CU children, must have `num_shader_arrays_per_engine * num_cu_per_sh`
compute units. If this geometry disagrees with the component hierarchy, the
loader warns once per GPU and leaves the shader-array width unknown. Reads
with unknown or unrepresentable geometry issue an `s_getreg_b32` warning and
write zero.

CDNA3/4 `HW_ID` exposes resident WAVE_ID/SIMD_ID and backed CU_ID/SE_ID
fields; SH_ID reads zero as specified by the ISA. CU_ID requires a known,
single-array geometry with 1–16 CUs per shader engine. SE_ID must fit in
three bits. SoC construction assigns each XCD its physical index.
`XCC_ID` exposes that index for values in 0–15. Other HW_ID fields remain
unsupported. Any HW_ID slice touching an unsupported bit rejects the entire
read; the default 32-bit HW_ID read therefore still warns and writes zero.
Unknown or unrepresentable identity fields likewise issue an `s_getreg_b32`
warning and write zero.

RDNA3/RDNA4 `HW_ID1` reports the wave slot, the CU's WGP and its half of it,
SA_ID and SE_ID. A CU's wave slots alternate between its two SIMDs, so slot
`s` reads SIMD `s % 2` and WAVE_ID `s / 2`. SIMD_ID, WGP_ID and SA_ID require
an even shader-array width of at most 32 CUs and at most two arrays per shader
engine; SE_ID must fit in three bits. DP_RATE reads 1 on gfx11 and gfx12 and
is unsupported on gfx11.5, which has no measured value. Reads touching an
unrepresentable field warn and write zero.

RDNA3/RDNA4 `HW_ID2` reports ME_ID 1, since every wave comes from a compute
queue, and STATE_ID 0. RocJITsu has no hardware queue slots, workgroup slots
or per-wave hardware VMID, so QUEUE_ID, PIPE_ID, WG_ID and VM_ID are
unsupported and the default 32-bit `HW_ID2` read warns and writes zero.

Omitted geometry fields inherit defaults selected by `gfx_target_version`.
For a smaller topology, set both `num_cu_per_sh` and
`num_shader_arrays_per_engine` to match its CU groups; for example, two arrays
of two CUs match a four-CU group. The topology need not grow to the generation's
default size to support WGP-ID reads.

The topology has no shader-array level. Within each shader engine, the first
`num_cu_per_sh` CU children form array 0, the next form array 1, and so on.
The WGP ID is the CU's shader-engine-local index modulo `num_cu_per_sh`.
For gfx1250 shader engines, KFD CU-mask bit order varies XCD fastest, followed
by shader engine, array, and WGP. Within an engine, array `a` and WGP `w` select
CU child `a * num_cu_per_sh + w`, which reports `WGP_ID = w`. The KFD mask loop
does not select direct-CU groups; their WGP IDs still follow CU child order.

### CPU arithmetic policy

The optional top-level `arithmetic` object selects one semantics mode for
instructions executed through rj-arith, regardless of GPU architecture.
Instructions not yet migrated to rj-arith retain their existing implementations
and do not use this setting.
On RDNA2 this includes FP32 FMA/FMAC, FP64 FMA, FP16 add/subtract/multiply,
and VOP3 floating-point comparisons.

```json
"arithmetic": {
  "semantics": "loose"
}
```

| `semantics` | rj-arith mode | Loose fallback | FP status reporting |
|---|---:|---|---|
| `loose` (default) | 0 | Loose arithmetic | No |
| `bit_exact_best_effort` | 1 | Allowed | No |
| `bit_exact_strict` | 2 | Forbidden | No |
| `bit_exact_strict_with_fp_status` | 3 | Forbidden | Required |

These names map directly to the corresponding `RJ_INTERNAL_ARITH_SEMANTICS_*` constants.
Modes 4–7 are reserved and unavailable. For instructions handled by rj-arith, strict requests fail through the
instruction-execution error mechanism when exact arithmetic or required FP
status is unavailable for that instruction or guest mode.

For one invocation, both launchers provide the shorthand `--bit-exact`:

```sh
rocjitsu --config gpu.json --bit-exact -- ./program
mirage run --profile mi350x --bit-exact -- python3 program.py
```

This boolean flag selects `bit_exact_best_effort`, overriding the JSON/profile
policy on every CU and GPU without changing the source file. It prefers exact
arithmetic where supported by rj-arith, with approximate fallback otherwise; it
neither guarantees exactness nor requests FP status. Omission (or
`--bit-exact=false`) leaves the configured policy unchanged. Use the JSON setting
for the complete expert choice, including strict modes.

The flag composes with `--cpu-thread-budget` and `--wait-checking`. Mirage also
accepts the persistent profile option `arithmetic_semantics`; `--bit-exact` takes
precedence over that option and `-o arithmetic_semantics=MODE` when enabled.
The native launcher rejects it with `--attach`: select the policy when starting
the daemon. Both launchers reject an explicit CPU policy override with hardware
DBT execution, which does not execute CPU arithmetic, or an enabled DBT guest
using an external `dbt_guest.simulator_config`, which requires configuring
`arithmetic.semantics` in the host simulator's file instead. When DBT uses the CPU simulator, strict
mode checks the translated instructions that execute on the simulated host.
For example, one gfx950 BF16 16×16×32 MFMA can lower to two gfx942 16×16×16
MFMAs. Strict support for those two instructions does not establish exactness
for the original gfx950 operation.

Loose permits numerical differences, including NaN handling and intermediate
rounding, and skips FP status reporting. For instructions handled by rj-arith,
strict modes reject unsupported requests rather than silently weakening their
contract; FP status is required only for instructions to which it applies.
For example, on RDNA4 with INVALID enabled in `TRAP_CTRL`, multiplying
infinity by zero with `s_mul_f32` in mode 3 writes NaN, sets the INVALID flag
and enters the ALU exception handler once. Modes 0–2 write the same NaN without
raising the exception. Delivery also requires `STATUS.TRAP_EN`: on a queue with
no guest trap handler or runtime trap route, mode 3 still writes NaN and sets
INVALID, but the debugger does not stop.

The shared rocjitsu library logs the effective arithmetic policies once per VM
initialization at info level. This includes per-CU policies, checkpoint restores
and all GPUs. The log defaults to warn, so no arithmetic message is printed in
normal launches; use `RJ_LOG=info` to see it. Neither launcher prints its own
arithmetic-semantics message.

A supplied top-level object overrides every CU's policy; an omitted `semantics`
field uses mode 0. Without that object, CU topology `config` entries may set
`arithmetic_semantics` individually. Unknown semantics names and per-CU keys starting with `arithmetic_` other than
`arithmetic_semantics` are rejected, including invalid per-CU policies hidden by a top-level
override. Unknown fields within `arithmetic` are rejected; `semantics` is its
only supported field. Unrelated objects retain their existing parsing policy.

The effective per-CU semantics is preserved in checkpoints. Checkpoints without
an arithmetic policy use mode 0.

**Upgrading older checkpoints.** When `compatibility` was the default, saving
a VM with no explicit arithmetic setting recorded `compatibility` in the CU
template and state. Restoring that checkpoint now returns
`ROCJITSU_STATUS_INVALID_FILE`, even for an idle VM. Resume it with a build
that supports its saved policy. Checkpoints saved with explicit `loose`
remain supported.

CPU capabilities are detected during initialization and cached in each CU,
without synchronized initialization during instruction execution.

Modes 0–3 are totally ordered: larger values impose stricter requirements.
For migrated instructions with architectural FP status, mode 3 requires faithful reporting.
Modes 0–2 leave FP status untouched, except that a wave with an ALU exception trap
enabled records modelled causes (see **ALU exception traps** below); ordinary
results such as comparison masks, SCC, EXEC and explicit register writes remain
required in every mode. Matrix instructions and DIV_SCALE have no FP status
output. DIV_SCALE still writes its ordinary per-lane condition mask in every
semantics mode. On observed gfx1201, FP8/BF8 DOT4 and FP32-output DOT2 likewise
leave FP status unchanged, including invalid and inexact cases; mode 3 accepts
those instructions.

**ALU exception traps.** A wave with any ALU exception trap enabled (`MODE.EXCP_EN`
before gfx12, `TRAP_CTRL` from gfx12) also records FP causes in modes 0–2, so a
debugger or trap handler sees the exception without mode 3. The causes come from
the RDNA4 model of the same operation on every architecture, while the result of
the instruction still follows the configured semantics, and a missing model never
fails the instruction. The model covers the ordinary vector ALU forms (VOP1, VOP2
and VOP3, including DPP and SDWA) of these FP32 and FP64 families: add, subtract,
multiply (including DX9/legacy), FMA and FMAC, division helpers (DIV_FIXUP,
DIV_FMAS), SQRT, RCP, RSQ, RCP_IFLAG, EXP, LOG, SIN and COS (FP32), LDEXP,
FRACT, FREXP, TRUNC, CEIL, FLOOR, RNDNE and the RDNA4 MIN_NUM, MAX_NUM, MINIMUM
and MAXIMUM. Other forms of those operations keep the configured status behavior
even with a trap enabled: scalar FP such as `s_mul_f32` (see the example above),
dual-issue VOPD such as `v_dual_mul_f32`, and the gfx12 pseudo-scalar `v_s_*`
transcendentals. Not modelled: FP16, packed, conversion and compare instructions,
MAD and MAC, FMA_DX9_ZERO, three-operand min/max/med, MULLIT, TRIG_PREOP, TANH,
the legacy CDNA MIN/MAX and exponent forms, and FMAC_F64 and the literal-operand
FMA forms. INEXACT, UNDERFLOW and INPUT_DENORM follow RDNA4 rules and can differ
on CDNA. Before gfx12 a set `MODE.DX10_CLAMP` suppresses every cause. Waves with
no trap enabled model nothing and leave TRAPSTS unchanged. Mode 3 keeps the
instruction's own reporting.

Decoding, register
addressing, memory operations, scheduling, HWREG access and trap delivery remain
rocjitsu responsibilities.

Matrix adapters forward FP16_OVFL where applicable. Floating-point WMMA ignores
guest rounding and denormal controls; integer WMMA does not accept those controls.
rocjitsu, including rj-arith, assumes the default host FP environment: round-to-nearest,
FTZ/DAZ disabled, and exceptions masked. rj-arith never explicitly changes host FP
controls. In local mode, the executable must satisfy this precondition too: linking with
`-ffast-math` can enable FTZ/DAZ before emulation starts. Arithmetic may set host sticky
exception flags. Nondefault host controls are outside the contract in every semantics
mode.

Scalar F16/F32 add, subtract, multiply, FMAC and the rounding conversions follow the
MODE rounding field of their destination format (MODE[1:0] for FP32, MODE[3:2] for FP16).
For example, under guest rounding toward +infinity `S_CVT_F32_I32 0x01000001` produces
`0x4b800001`, as on gfx1201, with strict numerical semantics.


### Host CPU level

Omit `host_cpu_level` to detect the host CPU and operating system capabilities.
An explicit top-level setting selects the named CPU level for both rj-array and
rj-arith in this simulation. Supported names are `scalar`, `x86-64-v3`,
`x86-64-v4`, and `x86-64-zen4`. A name bypasses detection: select a level
the host supports. Guest arithmetic semantics are independent.

When `dbt_guest.simulator_config` references a separate JSON file, the guest
configuration sets the host CPU level for translation and the referenced file
sets it for VM execution. Set `host_cpu_level` in both files to pin both stages.

Checkpoint restore detects the CPU level on the restoring host. A checkpoint
from a `scalar` simulation can therefore use SIMD when replayed on the same
machine. `rj_vm_restore_checkpoint()` offers no CPU-level override.

### Memory wait diagnostics

Ordinary memory wait diagnostics are enabled by default; gfx1250 XCNT replay-source
checks are off. Compute units warn when an instruction reads or overwrites a pending
memory result without a sufficient wait. Execution continues with eagerly computed values.

If warnings appear incorrect or checking slows a workload, disable both checks:

```sh
rocjitsu --config /path/to/config.json --wait-checking=off -- <command>
```

`--wait-checking MODE` and `--wait-checking=MODE` accept:

| Mode | Ordinary checks | gfx1250 XCNT checks |
|---|---|---|
| `on` | Enabled | Disabled |
| `off` | Disabled | Disabled |
| `all` | Enabled | Enabled |

The flag overrides both settings on every CU and GPU for this launch. It uses the
same config-copy mechanism as `--cpu-thread-budget`, leaving the source file unchanged.
Omitting it preserves the JSON settings and defaults. No rebuild is needed.
Both flags also work with `mirage run`, for profiles and explicit `--config`
files, in daemon and in-process modes. They compose in either order.
The native `rocjitsu` CLI refuses them with `--attach`, which joins an existing
daemon. Both CLIs refuse these overrides when an enabled DBT guest names an
external `dbt_guest.simulator_config`; configure the daemon or host simulator instead.

For a persistent override, set top-level `"wait_checking": "off"` (or `"on"` / `"all"`).
Without a global override, each `compute_unit` node's `config` array accepts
`memory_wait_diagnostics` (`warn` by default) and `xcnt_diagnostics` (`off` by default),
each with values `warn` or `off`. Invalid per-CU values are rejected even with a
global override. Checkpoints preserve each CU's effective diagnostic settings;
older checkpoints without these fields use the defaults. See
[memory wait diagnostics](memory-wait-diagnostics.md) for coverage and limitations.

Qualified [ISA diagnostics](isa-diagnostics.md) are always enabled, independently
of memory-wait checking. The checks use decoded fields and existing operands;
the coverage and legal exceptions are documented separately.

### KFD device sections

KFD device identity can be defined by `vm.gpu.device` for a simulated GPU and
by `dbt_guest.guest_device` for a DBT guest. These sections define properties
reported through the simulated sysfs topology (GPU ID, vendor/device IDs, CU
counts, memory sizes, etc.). A simulated device's properties must match the
component hierarchy defined in `topology`.

In either device section, a device with one or more regular SDMA engines must
explicitly set a nonzero `num_sdma_queues_per_engine` value.

## FlatBuffers schema

The JSON config is validated against FlatBuffers schemas in `schemas/`:

- `simulation_config.fbs` — topology and simulation parameters
- `checkpoint.fbs` — simulation state checkpointing

Checkpoints preserve the shader-array width used by gfx1250 `WAVE_HW_ID1.WGP_ID`
reads. Older checkpoints lack this geometry, so WGP-ID reads after restoring
them issue an `s_getreg_b32` warning and write zero; the simulator cannot infer a
shader-array-local ID from the shader-engine CU count alone. Saving such a restored
checkpoint again preserves that unknown geometry.

CDNA3/4 identity reads reuse restored resident slots and CU geometry. XCC_ID
is assigned during SoC construction on restore, before engine initialization. Older
checkpoints without shader-array geometry keep CU_ID unsupported.

The checkpoint stores one CU configuration for the topology. Saving requires
matching SGPR and VGPR block sizes, LDS capacities and wave slot counts across all CUs.

## Multi-GPU

Multi-GPU configs define multiple SoCs with distinct GPU IDs and
location IDs. Each GPU gets its own command processor, memory, and
cache hierarchy. The daemon manages all GPUs and routes KFD ioctls
to the correct device based on `gpu_id`.

`configs/gfx950_mi350x_kmd_2gpu.json` is the default multi-GPU
configuration for RCCL tests. `configs/gfx1250_mi455x_kmd_4gpu.json`
provides a four-GPU daemon topology through legacy GPU replication.
`configs/gfx1250_mi455x_4gpu_scaleup.json` is a separate explicit system
manifest. It connects four GPUs using one abstract switch for functional
testing. The four-GPU shape and links are simulator choices; they do not
describe a physical tray, switch, bandwidth, timing, or peer-memory
coherence. KFD peer discovery stays off until the routed data and coherence
paths qualify separately.

The corpus builds `hip_rccl_gfx1250_test` for the CDNA5 workload and
`hip_rccl_gfx950_test` for its two-GPU daemon cases. See the
[system CTS build and run instructions](https://github.com/ROCm/rocjitsu-test-corpus/blob/develop/corpus/system-cts/README.md).

## GWS wait budget

The compute-unit option `gws_wait_limit` defaults to 1,000,000 unpaused CU
steps without instruction progress from the waiting process. Executing an
instruction on any CU for that process resets its waits' inactivity budgets
(progress is published once per functional quantum);
other processes do not. Set it to `0` to allow unbounded waits,
or increase it for workloads that intentionally wait for later host submissions.
It measures execution work, not GPU cycles or elapsed wall time. Debugger and
runtime queue suspension do not consume this budget. CUs containing only GWS
waiters poll once per normal quantum, including when the execution quantum is
unlimited; parked waits do not shorten a co-resident producer's quantum.

A wait exceeding the budget emits the process, queue, dispatch, CU, wave,
resource and PC, faults the dispatch without publishing successful completion,
reports a wave-abort exception to the queue, cancels its replicas on every XCD,
and delivers failed native PM4 callbacks before stopping the VM with an error.
This is an inactivity timeout policy, not a deadlock diagnosis: a process that
keeps executing instructions can keep its waits alive indefinitely. Quiescence or insufficient
residency never releases a GWS wait. Barriers require an explicit GWS INIT;
unsupported residency can exhaust the budget but cannot produce a successful
rendezvous. Before checkpointing, processes must release their GWS resource
tables and any device GDS state that the checkpoint cannot serialize. Resident
RDNA2 waves may be running or waiting at a workgroup barrier once their memory
counters have drained. Checkpoints preserve CU-owned LDS. Release shared WGP LDS
and process-backed scratch reservations before saving. Restoring an active RDNA2 wave
requires its recorded process, memory and register allocations, and sticky
exception flags. An older checkpoint taken after all RDNA2 waves retired can
still be restored.
