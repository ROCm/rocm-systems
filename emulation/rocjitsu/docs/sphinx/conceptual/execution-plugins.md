---
myst:
    html_meta:
        "description": "Execution plugin system in rocjitsu, covering the ExecutionPlugin interface, multi-plugin dispatch, sink configuration, and built-in plugins for race detection and kernel logging."
        "keywords": "rocjitsu, ROCm, execution plugins, race detection, kernel logging, sink system, plugins, sinks"
---
# Execution plugin system

rocjitsu provides a pluggable execution plugin system that lets analysis
tools observe simulation events without modifying the core hardware
model. Each plugin receives callbacks at well-defined points during
wavefront execution, and all output flows through a configurable sink
system that separates diagnostic content from its destination.

## Hook points

Plugins implement callbacks on `ExecutionPlugin`. The compute unit and
command processor invoke these hooks during simulation. The plugin group
filters high-frequency callbacks by each plugin's hook settings and wave
subscription.

### Dispatch

Called when the command processor finishes processing a kernel dispatch
packet. The callback receives dispatch metadata including the entry PC,
grid dimensions, workgroup dimensions, register counts, and the kernel
name when symbol information is available in the code object.

### Memory

Called when a wavefront executes a memory instruction (global loads,
global stores, LDS reads, LDS writes). The callback provides the
instruction, address, and access width, giving plugins enough
information to track data flow and detect hazards.

### Register

Implement `AmdgpuRegisterHazardObserver::onAmdgpuRegisterHazard` to receive
findings from the core memory-wait scoreboard for subscribed waves. Set
top-level `wait_checking` to `"on"` when loading an observer. Each finding
identifies the producing and consuming instructions, register overlap and
required wait. The same pending operation can produce findings at several
instruction PCs.

Raw register reads and writes have separate callbacks. The group samples
`observes_sgpr_reads()`, `observes_vgpr_reads()`, `observes_vgpr_writes()` and
`observes_scalar_register_writes()` when it adds a plugin. Return `false`
for callbacks the plugin does not use.

### Barrier

Called as waves synchronize through a barrier. Three steps are reported
separately. A completed round *notifies* waves: `onAmdgpuBarrierResolved`
lists them. The round *arms* the wait of each notified wave whose
completion bit it set: `onAmdgpuBarrierRoundCompleted` lists those. A wave
*passes* its wait: `onAmdgpuBarrierWaitPassed` names the round that
released it. A target with a single `s_barrier` instruction reports all
three steps when the barrier resolves.

On gfx1250, where `s_barrier_signal` and `s_barrier_wait` are separate
instructions, plugins that track inter-wave synchronization update a wave's
ordering at two hooks:

- At `onAmdgpuBarrierWaitPassed`, the wave acquires the completed round:
  it is ordered after every signal that round counted.
- At `onAmdgpuBarrierStateRead`, the wave acquires only the signals counted
  so far. The hook reports an `s_get_barrier_state` that reads a nonzero
  signal count of a workgroup or named barrier, with the round in progress
  that counted those signals.

A plugin that updates ordering only at the wait reports a false race when a
wave polls the count and then reads LDS that a signalling wave wrote before
its signal.

A round shows which signals released a wait in this run, not which ones every
schedule needs. A plugin that implements `AmdgpuNamedBarrierObserver` can
order named waits by the releases that every legal wave schedule requires.
When the emulator can analyze a gfx1250 dispatch's named barriers,
`onAmdgpuNamedBarrierPlan` delivers the plan before each workgroup's waves
start. For each named wait, the plan lists, for each other wave, the last
`s_barrier_signal` or `s_barrier_leave` that must execute before the wait can
pass in every schedule. `onAmdgpuNamedBarrierLeave` reports each joined wave's
`s_barrier_leave` before the departure can complete a round. The race detector
publishes a wave's completed accesses at each listed instruction and acquires
them at the wait in place of the executed round. Dispatches without a plan
keep the round-based ordering.

### Waitcnt

Called when a wavefront executes `s_waitcnt` or one of its split-counter
variants. This lets plugins retire in-flight memory events that are now
known to have completed from the issuing wave's perspective.

## Multi-plugin dispatch

Multiple plugins can be active simultaneously. The plugin group dispatches
each callback to its subscribers in registration order and assigns each
plugin a sink for output. The default sink is standard error.

## Sink system

Plugins write all diagnostic output --- race reports, kernel logs,
profiling data --- through a sink abstraction rather than writing
directly to `stderr` or `stdout`. This makes output testable,
redirectable, and composable.

Three sink types are available:

| Sink type | Behavior |
|-----------|----------|
| `stderr` | Writes to standard error (the default). |
| `stdout` | Writes to standard output. |
| `file` | Writes to a per-plugin log file inside a specified directory. Each plugin writes to `<dir>/<plugin_name>.log`. |

Configure sinks in the rocjitsu JSON config with the `sinks` object. For example,
`{ "sinks": { "types": ["stderr", "file"], "dir": "/tmp/output" } }` sends
output both to the terminal and to per-plugin log files.

## Enabling plugins

Use `--plugin <name>` for launch-time plugin selection, or list plugins in the
JSON config when they need custom settings. `--plugin` is repeatable and requires
that each named plugin load successfully for that launch:

``` bash
rocjitsu --wait-checking=on --plugin race -- ./my_app
rocjitsu --profile mi350x --plugin logging -- ./my_app
```

## Built-in plugins

### Race detector

The race plugin reports register hazards found by the core memory-wait scoreboard. It checks LDS byte accesses and synchronization within each workgroup and attaches an instruction trace to each report.

The race plugin requires ordinary register wait checking on every compute unit, with XCNT replay checking disabled. Set top-level `"wait_checking": "on"` or pass `--wait-checking=on`. The loader checks the effective per-CU settings, including overrides.

The detector reports accesses to pending register results and overwrites
of registers still held as GDS or export sources. It also reports
conflicting accesses to the same LDS bytes when a wait or workgroup
synchronization is missing.

Detection operates at byte granularity: D16 (half-register) loads flag
races only on the affected bytes, and LDS races are tracked per byte.

Add the following top-level settings to a copy of the target configuration named `my_config.json`.

```json
{
  "wait_checking": "on",
  "require_all_plugins": true,
  "plugins": { "race": {} },
  "sinks": { "types": ["file"], "dir": "/tmp/output" }
}
```

``` bash
rocjitsu --config my_config.json -- ./my_app
# Race reports are written to /tmp/output/race.log
```

The plugin name for file sinks is `race`. For a hands-on walkthrough,
see [Detect a missing barrier with the race detector](../tutorials/race-detection-walkthrough.md).

### Kernel logging

The kernel logging plugin records kernel dispatch metadata and detects
MMA (matrix multiply-accumulate) instruction usage:

-   **Kernel dispatches**: entry PC, grid dimensions, workgroup
    dimensions, register counts, and kernel name (when available from
    the code object).
-   **MMA detection**: reports the first MFMA or WMMA instruction seen
    in each dispatch.

The plugin name for file sinks is `logging`.

``` bash
rocjitsu --plugin logging -- ./my_app
```

## Related pages

-   [Detect a missing barrier with the race detector](../tutorials/race-detection-walkthrough.md) --- step-by-step race detection tutorial
-   [waitcheck hazard analyzer reference](../reference/waitcheck.md) --- static
    wait-hazard checker for AMDGPU code objects
-   [API reference: virtual machine](../reference/api-vm.md) --- virtual
    machine C API reference
