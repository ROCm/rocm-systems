---
myst:
    html_meta:
        "description": "JSON topology configuration for rocjitsu, covering config file structure, range expansion syntax, pattern link expressions, KFD device fields, FlatBuffers validation, and pre-built configs."
        "keywords": "rocjitsu, ROCm, JSON, topology, configuration, FlatBuffers, simulation, GPU emulation, CDNA, RDNA"
---
# JSON topology configuration

rocjitsu describes GPU topologies declaratively in JSON. A single
configuration file defines the simulation parameters, the component
hierarchy (SoC, XCDs, shader engines, compute units, caches, and
memory), and the link connectivity between components. The VM creation
functions parse the JSON
against an embedded FlatBuffers schema, construct the full component
hierarchy, and load any program binaries before returning a ready-to-run
virtual machine handle.

For CMake-level build options that affect the configuration subsystem,
see [Install and build rocjitsu](../install/install.md). For a step-by-step
guide to writing or modifying a topology file, see
[Configure a simulated GPU topology](../how-to/configure-topology.md).

## Top-level fields

The root JSON object contains simulation-wide parameters and two nested
objects for the virtual machine and the topology.

``` json
{
  "config_version": 1,
  "max_ticks": 100000,
  "num_threads": 1,
  "cpu_dispatch_threads": 0,
  "exec_mode": "functional",
  "vm": { "arch": "cdna4" },
  "topology": {
    "root": { "..." : "..." },
    "links": [ "..." ]
  }
}
```

| Field | Type | Description |
|-------|------|-------------|
| `config_version` | int | Required in every simulator and DBT guest config. Must match the config version reported by `rocjitsu --version`. |
| `max_ticks` | int | Finite tick horizon. A finite run also stops if an active primary has no queued work before the limit; `0` means unlimited. |
| `num_threads` | int | Simdojo engine partitions, clamped to the aggregate XCD count. |
| `cpu_dispatch_threads` | int | Inclusive dispatch width per SoC; omitted/0 selects from preferred allocations, 1 forces serial. |
| `cpu_thread_budget` | int | Selection ceiling; omitted/0 uses affinity and target allocations. Positive values override the budget. |
| `async_helper_threads` | int | Shared MMA helpers: -1 selects the table, 0 disables, 1–128 overrides. |
| `arithmetic` | object | CPU arithmetic policy; see [CPU arithmetic policy](../../configuration.md#cpu-arithmetic-policy). |
| `wait_checking` | string | Override diagnostics on every CU and GPU: `on`, `off`, or `all`. Omission preserves per-CU settings and defaults. |
| `thread_allocations` | array | Preferred engine, dispatch and helper allocations for this target. Largest fitting effective allocation wins. |
| `agent_name` | string | Optional name for the stored Mirage agent. Defaults to the selected config's filename stem. |
| `profile_aliases` | string array | Optional alternate names for this GPU's builtin Mirage profile. |
| `exec_mode` | string | Execution mode: `"functional"` or `"clocked"`. |
| `vm.arch` | string | Target architecture, such as `cdna3`, `cdna4`, or `rdna4`. |

An optional `system` describes named nodes, their ordered GPU instances,
endpoints, and links. `local_node` selects the node instantiated by this VM.
For a multi-node manifest, pass a node ID to `rj_vm_create_for_node` or
`rj_vm_create_from_string_for_node`, or put that ID in `local_node` and use
the original creators. A NULL or empty API selector uses JSON `local_node`;
without either selector, the manifest must contain exactly one node. Only
the selected node's GPUs become local devices; links are descriptive until
the corresponding modeled transport admits an operation.
`system.coherence_domains` is also descriptive membership. Changing it does
not grant peer access or alter runtime cache maintenance, which is assembled
per SoC from the modeled routes.

`system.advertise_sdma_peer_links` defaults to `false`. Enable it on a
direct Infinity Fabric mesh to expose SDMA engine recommendations to
libhsakmt in functional daemon mode. This adds peers to the default VRAM
map. Use an explicit owner-only map for local cacheable allocations.

`num_threads` and `cpu_dispatch_threads` control different layers.
`num_threads` partitions whole XCD subtrees across Simdojo engine threads. A
single XCD is never split between engine partitions. In functional mode,
`cpu_dispatch_threads` controls the host parallelism used to execute accepted
CU work. Its pool is shared by all command processors in a SoC, and each width
is bounded by one plus the sum of CUs-1 across nonempty XCDs. Each submission
still uses at most its active CU count. The selection counts engines, all retained
dispatch workers and shared helpers: E + sum(D - 1) + H. Explicit knobs
override the selected allocation; configs without a table use serial defaults.
Clocked mode always uses serial dispatch. See the source
[configuration guide](../../configuration.md)
for table examples and `rocjitsu --thread-budget-table`.
`rocjitsu --cpu-thread-budget N` replaces JSON `cpu_thread_budget` for that launch.

Ordinary memory wait warnings are enabled by default; gfx1250 XCNT replay-source
checks are off. If warnings appear incorrect or checking slows a workload, use
`rocjitsu --config <file> --wait-checking=off -- <command>` to disable both.
`--wait-checking=on` enables ordinary checks only; `--wait-checking=all` also
enables XCNT. The flag overrides JSON settings on every CU and GPU for the launch,
leaving the source file unchanged. Omitting it preserves JSON settings and defaults.
The rocjitsu CLI accepts the same flag with profiles or `--config`, including
alongside `--cpu-thread-budget` in daemon and in-process modes.
See the source [memory wait diagnostics guide](../../memory-wait-diagnostics.md)
for coverage, per-CU controls and launch-mode restrictions.

`exec_mode` is matched literally. Only `"clocked"` selects cycle-accurate
mode. If the field is omitted or set to `"functional"`, `"cycle"`, or any
other value, rocjitsu runs in functional mode.


## Component hierarchy and range expansion

Components are arranged hierarchically under `topology.root`. Each
component node has a `name`, a `type`, and an optional `children` array.

``` json
{
  "name": "soc", "type": "soc",
  "children": [
    { "name": "vram", "type": "gpu_memory" },
    { "name": "xcd[0:8]", "type": "xcd", "children": ["..."] }
  ]
}
```

The **range expansion** syntax `xcd[0:8]` creates eight instances named
`xcd0` through `xcd7`. The range is half-open: the start value is
inclusive and the end value is exclusive. You can nest ranges at
multiple levels of the hierarchy --- for example, `se[0:4]` inside each
`xcd[0:8]` --- to produce a combinatorial set of components.

## Pattern link expressions

Links connect component ports. Rather than listing every connection
individually, the configuration uses **pattern expressions** with loop
variables to wire large topologies compactly.

``` json
{
  "pattern": "xcd[i].se[j].cu[k].req -> xcd[i].l2.cpl_[j*8+k]",
  "for_ranges": [
    { "var_name": "i", "start": 0, "end": 8 },
    { "var_name": "j", "start": 0, "end": 4 },
    { "var_name": "k", "start": 0, "end": 8 }
  ],
  "latency": 1,
  "weight": 10
}
```

Each entry in the `links` array can include:

-   `pattern` --- A string expression using bracket-delimited loop
    variables. The left-hand side names the source port and the
    right-hand side names the destination port, separated by `->`.
    Arithmetic expressions such as `j*8+k` are evaluated during
    expansion.
-   `for_ranges` --- An array of range descriptors, each specifying
    `var_name`, `start` (inclusive), and `end` (exclusive). The link is
    instantiated for every combination of range values.
-   `latency` --- Simulation latency for the link.
-   `weight` --- Link weight used by the simulation scheduler.

For a topology with 8 XCDs, 4 shader engines per XCD, and 8 compute
units per shader engine, the example above produces 256 links from a
single pattern entry.

## KFD device section

Configs intended for KFD or daemon mode (`RJ_VM_MODE_LOCAL` or
`RJ_VM_MODE_DAEMON`) include a `vm.gpu.device` section. This section
defines the properties that the simulated driver exposes through the
sysfs topology interface, such as GPU ID, vendor and device IDs, compute
unit counts, memory sizes, cache parameters, and marketing name. These
values must be consistent with the component hierarchy defined in
`topology`.

The fields in this section correspond to the members of
`rj_vm_gpu_info_t` documented in [API reference: virtual machine](../reference/api-vm.md). When `rj_vm_gpu_info` is called, the returned structure
reflects the device section values from the active configuration.

## FlatBuffers schema validation

The JSON configuration is validated against FlatBuffers schemas located
in the `schemas/` directory of the repository:

-   `simulation_config.fbs` --- Covers topology and simulation
    parameters.
-   `checkpoint.fbs` --- Covers simulation state checkpointing (see
    [Save and restore a simulation checkpoint](../how-to/checkpoint-restore.md)).

Validation occurs at VM creation time. If the JSON does not conform to
the schema, `rj_vm_create` returns `ROCJITSU_STATUS_ERROR`. Common
validation failures include missing required fields, type mismatches,
and malformed range expressions.

## Pre-built configurations

The `configs/` directory ships several ready-to-use topology files:

| File | Description |
|------|-------------|
| `gfx90a_mi210_kmd.json` | Single CDNA2 GPU, daemon or KFD mode. |
| `gfx942_cdna3.json` | Single CDNA3 GPU, standalone simulation. |
| `gfx942_cdna3_kmd.json` | Single CDNA3 GPU, daemon or KFD mode. |
| `gfx950_mi350x.json` | Single CDNA4 GPU, standalone simulation. |
| `gfx950_mi350x_kmd.json` | Single CDNA4 GPU, daemon or KFD mode. |
| `gfx950_mi350x_kmd_2gpu.json` | Two CDNA4 GPUs, multi-GPU daemon mode. |
| `gfx1250_mi455x.json` | Single CDNA5 GPU, standalone or PCI/VFIO simulation. |
| `gfx1250_mi455x_kmd_4gpu.json` | Four CDNA5 GPUs, multi-GPU daemon mode. |
| `gfx1250_mi455x_4gpu_scaleup.json` | Functional four-GPU fixture with explicit local fabric routes; peer discovery remains off. |
| `gfx1250_mi455x_kmd_2node_net.json` | Schematic two-node, one-GPU-per-node RCCL NET fixture. |
| `gfx1250_mi455x_kmd_4node_2gpu_if.json` | Four-node, two-GPU-per-node mixed P2P/NET fixture; see the [same-host RCCL gate](https://rocm.github.io/rocm-systems/rocjitsu/same-host-pod-rccl-gate/#run-this-gate). |
| `gfx1010_rx5700xt.json` | Radeon RX 5700 XT (RDNA1), 40 active compute units |
| `gfx1011_v520.json` | Radeon Pro V520 (RDNA1), 36 active compute units, 8 GiB HBM2 |
| `gfx1012_rx5500xt.json` | Radeon RX 5500 XT (RDNA1), 22 active compute units, 8 GiB GDDR6 |
| `gfx1030_rx6800xt.json` | Radeon RX 6800 XT (RDNA2), 72 active compute units |
| `gfx1100_w7900.json` | Single RDNA3 GPU, standalone simulation. |
| `gfx1151_8060s.json` | Single Radeon 8060S with 40 compute units, standalone simulation. |
| `gfx1201_r9700.json` | Single RDNA4 GPU, standalone simulation. |

The V520 profile enables 36 of 40 physical compute units. The RX 5500 XT
profile enables 22 of 24. Both profiles can produce a `Shader-array geometry mismatch`
warning because the simulator instantiates only the active compute units.
The driver reports a synthetic mask of active pairs. The exact positions
of disabled pairs on a particular board are unknown.

For scripts that used the retired `gfx950_mi355x*.json` files, use the corresponding `gfx950_mi350x*.json` paths. All three configurations describe the MI350X (PCI device ID `0x75a0`).

Existing HIP test builds can retain the retired single-GPU path in `CMakeCache.txt`.
Reconfigure with `-U RJ_HIP_TEST_CONFIG` to restore the MI350X default if that
entry points to a retired file.


The `_kmd` suffix identifies presets intended for KFD or daemon use; the VM
mode, rather than the filename, determines whether the simulated driver is
initialized. Use `RJ_VM_MODE_DEFAULT` for caller-driven `rj_vm_step` or
`rj_vm_run`, and local or daemon mode for simulated KFD use. The explicit
four-GPU scale-up schematic also supports local or daemon mode despite having
no `_kmd` suffix.

The gfx1250 standalone profile can also back the Linux VFIO-user server. That
compute-only PCI profile requires an AMDGPU guest containing commit
`4e07da515d1c` or an equivalent backport so discovery accepts the intentional
absence of VCN, UVD, and JPEG hardware. See
[Run a QEMU VFIO-user compute guest](/how-to/qemu-vfio.md).

## Multi-GPU configurations

Multi-GPU configs define multiple SoCs, each with a distinct GPU ID and
location ID. Every GPU receives its own command processor, memory
subsystem, and cache hierarchy. In daemon mode, the simulated driver
manages all GPUs and routes KFD ioctls to the correct device based on
`gpu_id`. The `gfx950_mi350x_kmd_2gpu.json` config provides a working
two-GPU configuration used with RCCL collective tests.
