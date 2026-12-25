---
name: rocprof-compute-pc-sampling
description: Collects and analyzes rocprof-compute PC sampling to show which individual instructions in an AMD GPU kernel are hot and why wavefronts stall there, with ISA and source line attribution. Use when the user asks which instruction or source line is slow, asks about stall reasons, wants instruction-level or ISA-level detail, or wants hotspots inside a single kernel. Not for CUDA tools, Windows, or whole-application timing.
---

# PC sampling

PC sampling answers a question counters cannot: which instruction inside the
kernel is hot, and what the wavefront was waiting on. Use it after counters
have already identified the kernel worth this level of detail.

PC sampling is experimental. Every command below needs `--experimental`, and
option names can change between releases, so run
`rocprof-compute profile --experimental --help` before choosing flags.

## Before you start

If `command -v rocprof-compute` finds the tool and
`rocprof-compute analyze --debug-verify-deps` passes, skip this section.
On ROCm 10.2, use `--verify-deps` instead of `--debug-verify-deps`.

Otherwise, check that ROCm and a GPU are present:

```bash
rocminfo
amd-smi list
```

If either command fails, ROCm is not installed or no GPU is visible. Stop and
point the user to "Install the ROCm Core SDK" in the
[install guide](../../docs/install/core-install.rst). Installing rocprof-compute
alone does not help.

Check the GPU against
[compatible accelerators](../../docs/reference/compatible-accelerators.rst).
Match its gfx ID (for example `gfx1201`), which
`rocminfo | grep -E 'Name:\s+gfx'` prints. If the GPU is not supported, stop
and tell the user.
If the table marks the GPU as experimental, add `--experimental` to every
`rocprof-compute profile` and `rocprof-compute analyze` command.

On gfx115x and gfx120x GPUs, counters can read zero while the performance level
is `AUTO` (see the [FAQ](../../docs/reference/faq.rst)). Check the level with
`amd-smi metric --perf-level`. If it reads `AUTO`, ask the user to run
`sudo amd-smi set --perf-level STABLE_STD` before profiling, and
`sudo amd-smi set --perf-level AUTO` when done. Without `--gpu`, these commands
apply to every GPU. On a machine with several GPUs, add `--gpu <id>` (from
`amd-smi list`) to change only the GPU you profile.

Then follow "Install the analyze mode dependencies" in the
[install guide](../../docs/install/core-install.rst), which installs
rocprof-compute in a virtual environment of its own. Use the nightly index so the
version matches these skills. Activate that environment with
`source <venv>/bin/activate` before you run rocprof-compute, and confirm with
`rocprof-compute analyze --debug-verify-deps`. If the application is a Python
script, note the full path of its Python before you activate, and run the
script with that path.

Profile and analyze with the same rocprof-compute version. If the user has a
workload from another version, profile the application again with this
version.

## 1. Check what the hardware supports

```bash
rocprofv3-avail info --pc-sampling
```

This reports the sampling methods the installed device accepts and the valid
interval range. Two methods exist:

- `stochastic` samples in hardware and is the only method that records a stall
  reason. It requires MI300 or newer.
- `host_trap` works more widely but records no stall reason, and its samples
  can land a little past the instruction responsible.

`--pc-sampling-method` defaults to `stochastic`. Fall back to `host_trap` only
when the device rejects stochastic.

Start with the default interval: leave out `--pc-sampling-interval`. Change it
only when the analysis shows too few or too many samples, and keep it within
the range the command above prints. Stochastic intervals are counted in cycles
and must be a power of two. Host-trap intervals are in microseconds.

## 2. Build for source attribution

Samples always map to the kernel's assembly. Mapping assembly back to a source
line requires debug info in the application, for example `hipcc -g`. Without
it, the `Source` column in CSV output is empty.
Keep optimization flags on; profiling a `-O0` build measures the wrong program,
and `-O0` is not supported. A device function the compiler did not inline
stays a separate function that the kernel calls. This happens at `-O0` (such
as `__syncthreads`), and with `__noinline__` or recursion in optimized builds.
Its samples count toward the kernel with correct counts, but they have no ISA
or source line. Before ROCm 10.4, those samples had ISA and a source line, but
their source file was not exported.

Ask about the build before collecting, because rebuilding afterwards means
re-profiling.

## 3. Collect

```bash
rocprof-compute profile \
    --experimental \
    --pc-sampling \
    --pc-sampling-method stochastic \
    --name <workload_name> \
    -- <application> <args>
```

PC sampling does not collect counters. A PC-sampling-only profile cannot be
combined with the framework tracing options, and it will not populate the
counter panels. When the user needs both, collect two workloads.

## 4. Analyze

```bash
rocprof-compute analyze --path ./workloads/<name>/<gpu_model>
```

The PC sampling table shows one row per kernel, hottest first, so it picks the
kernel to look at. `--pc-sampling-rows` defaults to 10 kernels; pass `0` for
every kernel.

Read the table as:

| Column | Meaning |
|---|---|
| Sample count | how often execution was in the kernel |
| Stall reason | what the kernel's wavefronts were waiting on, stochastic sampling only |
| `hotspot_percent` | share of the workload's time spent in the kernel |
| `hole_percent` | share of the workload's time lost in the kernel: its waves waited and no other wave kept the execution pipeline busy |
| `active_percent` | share of the workload's time in which the kernel's sampled wave issued |
| `valu_active_percent`, `matrix_active_percent` | the active percent of the kernel's VALU and MATRIX instructions |

The last four rows exist only for stochastic sampling. On a GPU where analyze
does not know which execution pipeline runs each instruction, it warns and
leaves `hole_percent`, `valu_active_percent` and `matrix_active_percent` empty.
Each percent is a share of all samples in the workload, so the percents of
different kernels compare directly. A kernel with a high `hole_percent` loses
the most time and is the one to look at first.

`matrix_active_percent` counts MFMA issues, not busy cycles, so it is much
lower than the counter-based `MFMA Util` metric. Do not compare the two.

With stochastic sampling, `active_thread_percent` is a weighted average, where
the weight of a sample is its wave occupancy. Before ROCm 10.4, it was a plain
average over the samples.

For the hot instructions of that kernel, export the annotated disassembly
(step 5) and open the kernel's ISA CSV.

A high sample count marks a hot instruction, not a defective one. A loop body
is supposed to be hot. What matters is a hot instruction whose stall reason
says it is waiting: a memory stall on a load means the kernel is latency-bound
there, and the fix is usually coalescing, prefetching, or more independent work
between the load and its use.

Stall reasons and what each one implies are listed in
[pc_sampling.rst](../../docs/how-to/pc_sampling.rst). Do not interpret a stall
reason from host-trap data; it does not record one.

## 5. Export annotated disassembly

```bash
rocprof-compute analyze --path ./workloads/<name>/<gpu_model> \
    --output-format csv --output-name pc_report
```

CSV output writes per-kernel annotated disassembly into a
`per_kernel_pc_sampling/` directory, with sample counts and source lines beside
each instruction. With stochastic sampling, each instruction also has its
`Hole percent`, `Active percent` and `Hotspot percent`, and its
`Hardware instruction type`, which is the execution pipeline that the hardware
reported. Sort by `Hole percent` to find the instructions that lose the most
time. `--output-format db` stores the same content in the analysis database.
Both disable terminal output.

CSV output also writes `<file>_pc_sampling.csv` beside each captured source
file, with the sample counts of every source line and the ISA rows each line
compiled to. Start there to find the hottest source line.

## 6. When there are too few samples

A short kernel may not accumulate enough samples to be meaningful. Increase the
work the kernel does, or shorten the interval within the range the device
accepts, rather than drawing conclusions from a handful of samples.

For multi-process workloads, the PC sampling table combines each kernel's
samples from all processes, so use it only to pick the kernel. The per-kernel
ISA files keep each process and code object separate; read the instructions
there. See the multi-process sections of
[pc_sampling.rst](../../docs/how-to/pc_sampling.rst).
