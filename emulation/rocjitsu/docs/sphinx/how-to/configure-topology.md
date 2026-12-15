---
myst:
    html_meta:
        "description": "How to select, edit, and use a JSON configuration file to define a simulated GPU topology in rocjitsu, including multi-GPU setups and C API usage."
        "keywords": "rocjitsu, ROCm, GPU topology, JSON configuration, simulation, rj_vm_create, multi-GPU, CDNA, RDNA"
---

# Configure a simulated GPU topology

rocjitsu uses a declarative JSON configuration file to describe the simulated GPU hardware: the component hierarchy, link connectivity, simulation parameters, and device properties exposed through the emulated sysfs topology. This page explains how to choose a configuration, adjust its key fields, build a multi-GPU configuration, and create a virtual machine from C code.

For a full description of the JSON schema and its FlatBuffers validation, see [JSON topology configuration](/conceptual/json-configuration.md).

## Select a configuration file

Pre-built configurations ship in the `configs/` directory:

| File | Description |
| --- | --- |
| `gfx90a_mi210_kmd.json` | Single CDNA2 GPU (daemon or KFD mode) |
| `gfx942_cdna3.json` | Single CDNA3 GPU (standalone simulation) |
| `gfx942_cdna3_kmd.json` | Single CDNA3 GPU (daemon or KFD mode) |
| `gfx950_mi350x.json` | Single CDNA4 GPU (standalone simulation) |
| `gfx950_mi350x_kmd.json` | Single CDNA4 GPU (daemon or KFD mode) |
| `gfx950_mi350x_kmd_2gpu.json` | Two CDNA4 GPUs (multi-GPU daemon mode) |
| `gfx1250_mi455x.json` | Single CDNA5 GPU (standalone or PCI/VFIO simulation) |
| `gfx1250_mi455x_kmd_4gpu.json` | Four CDNA5 GPUs (multi-GPU daemon mode) |
| `gfx1250_mi455x_4gpu_scaleup.json` | Functional four-GPU fixture with explicit local fabric routes; peer discovery remains off |
| `gfx1250_mi455x_kmd_2node_net.json` | Schematic two-node, one-GPU-per-node RCCL NET fixture |
| `gfx1250_mi455x_kmd_4node_2gpu_if.json` | Four-node, two-GPU-per-node mixed P2P/NET fixture; see the [same-host RCCL gate](https://rocm.github.io/rocm-systems/rocjitsu/same-host-pod-rccl-gate/#run-this-gate) |
| `gfx1010_rx5700xt.json` | Radeon RX 5700 XT (RDNA1), 40 active compute units |
| `gfx1011_v520.json` | Radeon Pro V520 (RDNA1), 36 active compute units, 8 GiB HBM2 |
| `gfx1012_rx5500xt.json` | Radeon RX 5500 XT (RDNA1), 22 active compute units, 8 GiB GDDR6 |
| `gfx1030_rx6800xt.json` | Radeon RX 6800 XT (RDNA2), 72 active compute units |
| `gfx1100_w7900.json` | Single RDNA3 GPU (standalone simulation) |
| `gfx1151_8060s.json` | Single Radeon 8060S with 40 compute units (standalone simulation) |
| `gfx1201_r9700.json` | Single RDNA4 GPU (standalone simulation) |

For scripts that used the retired `gfx950_mi355x*.json` files, use the corresponding `gfx950_mi350x*.json` paths. All three configurations describe the MI350X (PCI device ID `0x75a0`).
For existing HIP test builds, see the [CMake cache migration instructions](../conceptual/json-configuration.md#pre-built-configurations).

The `_kmd` suffix identifies presets intended for KFD or daemon use. Select
the VM mode explicitly: default mode is for caller-driven simulation, while
local or daemon mode initializes the emulated driver for HIP or HSA ioctls.
The explicit four-GPU scale-up schematic also supports local or daemon mode
despite having no `_kmd` suffix.

The gfx1250 standalone profile also supplies the compute-only PCI function used
by the VFIO-user server. Follow
[Run a QEMU VFIO-user compute guest](qemu-vfio.md) for its guest-kernel,
firmware, and launch requirements.

## Edit key fields

Copy a pre-built config and modify the fields that matter for your workload. The top-level JSON structure looks like this:

``` json
{
  "config_version": 1,
  "max_ticks": 100000,
  "num_threads": 1,
  "cpu_dispatch_threads": 0,
  "exec_mode": "functional",
  "vm": { "arch": "cdna4" },
  "topology": { "..." : "..." }
}
```

Set `config_version` to the integer reported by `rocjitsu --version` for your build.

### `max_ticks`

An integer that sets a finite simulation-tick horizon. The VM stops when all
primary components signal completion, when quiescence is detected, or when this
limit is reached --- whichever comes first. If every partition becomes idle
before the limit while a primary remains active, the finite run stops at the
last processed tick rather than waiting for future async work. Set to `0` for
unlimited ticks (the VM waits for active primaries until completion or an
explicit stop request).

### `num_threads`

The number of Simdojo engine partitions. rocjitsu assigns whole XCD subtrees to
these partitions and clamps the value to the aggregate XCD count. Set to `1` to
keep all XCDs on one engine partition.

### `cpu_dispatch_threads`

The host-thread width used to execute accepted CU work in functional mode. A
nonzero value is applied per SoC and shared by all command processors in that
SoC. Omission or `0` selects a preferred allocation from `thread_allocations`;
`1` forces serial dispatch. The shared pool covers concurrent XCD submissions;
its width is bounded by one plus the sum of CUs-1 across nonempty XCDs.
Each submission uses at most its active CU count.
Clocked mode always uses a width of one.

### `async_helper_threads`

Shared MMA helpers across the VM's CUs. Omission or -1 selects from the target
table. Zero disables helpers. Explicit values range from 0 to 128. All current
matrix handlers execute synchronously and all shipped presets use zero helpers. See
[asynchronous MMA execution](../../async-instructions.md).

### Execution budget and preferred allocations

`cpu_thread_budget` is a ceiling for engines, retained dispatch workers and shared MMA helpers:
E + sum(D - 1) + H. Its default is process affinity and the target allocation
table. The single-GPU gfx942 and gfx950 presets use up to 48 execution threads,
and gfx1250 uses up to 64. See the
[preferred allocations](../../configuration.md#thread-accounting-and-preferred-allocations)
for per-target granules. A positive budget overrides affinity. The selector picks the largest fitting
entry in `thread_allocations`; it leaves unused budget between granules.
Explicit E/D/H knobs take priority and may exceed the automatic budget. A config
without a table uses serial defaults for unspecified knobs.

Use `rocjitsu --config <path> --thread-budget-table` to show expected allocations
without starting a VM. `rocjitsu --cpu-thread-budget N` replaces the JSON ceiling
for that launch. Mirage embeds the native tables in its rocjitsu backend.

### `exec_mode`

The execution model for compute units. Accepted values are `"functional"`
(instruction-accurate, no timing) and `"clocked"` (cycle-accurate timing).

### `vm.arch`

The ISA architecture name that the VM models. This string selects the instruction decoder, execution bodies, and hardware constants. Values used in the shipped configs include `cdna3`, `cdna4`, and other architecture names matching the supported architecture table.

## KFD device section

KFD-mode configs include a `vm.gpu.device` section that defines the properties reported through the simulated sysfs topology. These properties must match the component hierarchy defined in the `topology` section. Fields in this section include GPU ID, vendor and device IDs, compute unit counts, memory sizes, cache parameters, and similar hardware descriptors.

## Build a multi-GPU configuration

Multi-GPU configs define multiple SoCs, each with a distinct GPU ID and location ID. Every GPU receives its own command processor, memory model, and cache hierarchy. The daemon manages all GPUs and routes KFD ioctls to the correct device based on `gpu_id`.

The file `configs/gfx950_mi350x_kmd_2gpu.json` is a working two-GPU
configuration used by the RCCL collective tests. To extend it:

1.  Duplicate the SoC subtree in the `topology.root.children` array.
2.  Assign each SoC a unique `gpu_id` and `location_id` in its device section.
3.  Add the corresponding link entries connecting each SoC's internal components.

## Create a VM from C code

The rocjitsu C API provides file and string creators, each with a node-aware
variant:

-   `rj_vm_create` --- accepts a file path to a JSON config.
-   `rj_vm_create_from_string` --- accepts a JSON string directly.
-   `rj_vm_create_for_node` --- accepts a file path and a node selector.
-   `rj_vm_create_from_string_for_node` --- accepts JSON text and a node selector.

A multi-node `system` manifest needs a selected node. Pass its ID to a
node-aware creator, or set `local_node` in the JSON. A NULL or empty API
selector uses `local_node`; if neither is present, the graph must contain
exactly one node. Legacy one-node configs continue to work with the original
creators.

All four functions take a `rj_vm_mode_t` parameter that controls
initialization depth:

| Mode | Behavior |
| --- | --- |
| `RJ_VM_MODE_DEFAULT` | Standalone simulation. The caller drives execution through `rj_vm_step` or `rj_vm_run`. Topology and driver are not initialized. |
| `RJ_VM_MODE_LOCAL` | Single-process serving through the C API or LD_PRELOAD interposer. Topology is generated, the driver is opened for in-process KFD commands, and the engine has no tick limit. Creation does not start execution: a C API host drives the engine through `rj_vm_step` or `rj_vm_run`. C API use does not require the interposer. |
| `RJ_VM_MODE_DAEMON` | Multi-process serving. Same as local mode, plus GPU allocations have shareable backing handles (memfds or opaque tokens) for cross-process sharing. |

### Create from a file path

``` c
#include "rocjitsu/vm/rj_vm.h"

rj_vm_t *vm = NULL;
rj_status_t status = rj_vm_create("configs/gfx950_mi350x_kmd.json",
                                   RJ_VM_MODE_LOCAL, &vm);
if (status != ROCJITSU_STATUS_SUCCESS) {
    fprintf(stderr, "rj_vm_create failed: %d\n", status);
    return 1;
}
```

### Create from a JSON string

``` c
const char *json =
    "{\"config_version\":1,\"max_ticks\":100000,\"vm\":{\"arch\":\"cdna4\"},"
    "\"topology\":{\"root\":{\"name\":\"soc\",\"type\":\"soc\",\"children\":["
    "{\"name\":\"vram\",\"type\":\"gpu_memory\"}]}}}";
rj_vm_t *vm = NULL;
rj_status_t status = rj_vm_create_from_string(json, RJ_VM_MODE_DEFAULT, &vm);
```

For the complete VM lifecycle API --- stepping, checkpointing, device commands, and memory mapping --- see [API reference: virtual machine](/reference/api-vm.md).
