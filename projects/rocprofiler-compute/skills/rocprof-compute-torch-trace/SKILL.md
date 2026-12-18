---
name: rocprof-compute-torch-trace
description: Attributes AMD GPU kernel performance counters back to the PyTorch, Triton or JAX operators that launched them, using rocprof-compute ML API tracing. Use when the user asks which PyTorch layer or operator is slow, wants to map GPU kernels to model code, profiles a training or inference script, asks about torch.compile and Inductor kernels, or wants to select user-defined ROCTx regions from a traced Python profile. Not for CUDA tools, Windows, compiled non-Python binaries, or starting and stopping a profile at ROCTx ranges.
---

# Map GPU kernels to ML framework operators

Profiling a PyTorch model with counters alone gives kernel names, which say
little about the model. Torch tracing annotates the run so each kernel can be
traced back to the operator that launched it.

ML API tracing is experimental. Every command needs
`--experimental`, and option names can change between releases, so run
`rocprof-compute profile --experimental --help` first.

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

## 1. Check the requirements

Torch tracing needs PyTorch installed against a matching ROCm. PyTorch 2.13
and 2.14 use the prebuilt native collector, which records operators on every
thread, including autograd workers. Other versions, or a missing or unusable
collector, warn and use `TorchDispatchMode` with reduced coverage on the Python
thread where it is active. Confirm the version and check the loader message
before interpreting missing backward operators as an absence of GPU work.

The workload must be a Python command or Python script; the tracer cannot
annotate a compiled binary. The collector is a generic prebuilt
`torch_trace_collector.so` and needs no PyTorch or Python development packages
to build. The workload still needs Python-compatible `roctx` bindings. The
full requirement list is in the Torch trace section of
[profile mode](../../docs/how-to/profile/mode.rst).

## 2. Collect

```bash
rocprof-compute profile \
    --experimental \
    --trace-ml-api torch \
    --speed-of-light \
    --name <workload_name> \
    -- python <script.py> <args>
```

On ROCm 10.2 and earlier, use `-b sol` instead of `--speed-of-light`.

For Triton kernels launched through Triton's Python runtime (`@triton.jit`):

```bash
rocprof-compute profile --experimental --trace-ml-api triton --name <name> -- python <script.py>
```

`torch.compile` / Inductor fused kernels use PyTorch's static launcher, so they
do not get `|triton` ranges. Attribute them with `--trace-ml-api torch`.

`--trace-ml-api` also traces other frameworks. See ML API trace in
[profile mode](../../docs/how-to/profile/mode.rst) for the list. ROCm 10.4 added
JAX.

Run a JAX or `torch.compile` program once before you profile it, so that its
compilation cache is warm. See ML API trace in
[profile mode](../../docs/how-to/profile/mode.rst).

If application replays record different operator markers, analyze stops
with a "Pass marker mismatch" error. Profile with `--iteration-multiplexing`
so counters are collected in one run. The first replay can launch extra
kernels. Later replays can launch a fixed subset of the kernels from that
first replay. That pattern can come from a cold compilation cache. Running
the workload once before you profile it may help. See ML API trace in
[profile mode](../../docs/how-to/profile/mode.rst).

Several frameworks combine, as in `--trace-ml-api torch triton`. User-defined ROCTx regions
are included with every `--trace-ml-api` run. A bare `--trace-ml-api` traces
all supported ML frameworks as well.

On ROCm 10.2 and earlier, use `--torch-trace`, `--triton-trace` and
`--ml-api-trace` instead of `--trace-ml-api torch`, `--trace-ml-api triton` and
a bare `--trace-ml-api`, and use `--list-torch-operators`,
`--list-triton-operators`, `--torch-operator` and `--triton-operator` instead of
`--list-operators torch`, `--list-operators triton` and `--operator`.

Tracing adds overhead on top of the usual counter replay. Profile a few
iterations of a steady-state model rather than a full training run, and skip
warmup. `ROCPROFCOMPUTE_ROCTX_DEEP_TENSOR_WRAPS=0` reduces instrumentation
overhead by dropping the device and layout wraps; see
[profile mode](../../docs/how-to/profile/mode.rst) for what that costs you.

Tracing cannot be combined with attaching to a running process, and cannot be
combined with a PC-sampling-only profile.

### Collect only what the question needs

Never run a full profile. It replays the application once per counter pass and
also runs the roofline benchmarks.

- List what this GPU can collect with `rocprof-compute --list-metrics`, and a
  block's metrics with `rocprof-compute --list-metrics <alias>`. On ROCm 10.2
  and earlier, use `--list-blocks <gfx_arch>` and `--list-metrics <gfx_arch>`.
  Pass `-b` only the block aliases, block ids, or metric ids (for example
  `lds.util`) the question needs. Aliases differ by architecture. On ROCm 10.3
  and earlier, metric ids are numeric, such as `2.1.0`.
- `--set <set_name>` collects a predefined topic in one pass.
  `rocprof-compute profile --list-sets` lists the sets.
- Add `-k <kernel_name>` when the user names the kernels that matter.
- Unless the question is about roofline, select blocks with `-b` and leave out
  block 4 (`roof`), so the roofline benchmark is skipped.
- `--iteration-multiplexing` spreads counters over repeated dispatches of each
  kernel with the same launch parameters, so it only helps when each profiled
  kernel runs many times with the same launch parameters. Pair it with `-k`.
  See Iteration multiplexing in
  [profile mode](../../docs/how-to/profile/mode.rst).
- Tell the user which analysis panels the narrower profile leaves empty.

## 3. List the captured operators

List when you need the operator names from this run; filtering does not
require a prior list. Do not pass `--list-operators` and `--operator`
on the same command; listing ignores the filter. These flags require
`--output-format stdout` (the default):

```bash
rocprof-compute analyze \
    --path ./workloads/<name>/<gpu_model> \
    --experimental --list-operators torch
```

This prints the operators as a call tree sorted by GPU duration, with
`file:line` on each node that recorded a source location, plus kernel
launch statistics, so it also shows which operators are worth opening.
Torch and Triton nodes also show the arguments of their calls as `args=(...)`,
or as an `args variants` block when the calls differ. On ROCm 10.2 and earlier, no
node shows arguments. On ROCm 10.3, only torch nodes do.

The Triton equivalent is `--list-operators triton`.

`--list-operators user` lists each user ROCTx region with everything that
ran inside it.

## 4. Filter to an operator

```bash
rocprof-compute analyze \
    --path ./workloads/<name>/<gpu_model> \
    --experimental --operator 'torch:*relu*'
```

Patterns are shell-style globs, not regexes, matched against a `/`-separated
operator hierarchy. `*relu*` contains relu, `*/aten::addmm` is an addmm leaf
on the reconstructed path. Several patterns can be given. A pattern without
a prefix uses the prefix before it. Bare `--operator` or `**` matches
everything.
Quote patterns so the shell does not expand them.

`--operator 'triton:*rmsnorm_kernel*'` works the same way.

`--operator 'user:*UserDefined*'` selects matching user ROCTx regions with
everything inside them. Other patterns in the same command add operators.
They never remove anything from a selected region.

Worked examples are in the PyTorch operator analysis section of
[the analyze CLI guide](../../docs/how-to/analyze/cli.rst).

## 5. Read the result

Attribution tells you which operator owns the kernel time. It does not tell you
why that kernel is slow. Once an operator is identified, analyze its kernels
like any other: Speed-of-Light first, then the memory or roofline path.

An operator that is slow because it launches thousands of tiny kernels is a
different problem from one slow kernel, and the launch statistics in the
operator list are what distinguish the two.

## 6. ROCTx scope

rocprof-compute uses ROCTx internally: torch tracing injects ROCTx regions to
annotate operators, which is what makes attribution possible.

rocprof-compute does not start, stop, or resume counter collection at a user-authored
ROCTx range. User-defined ROCTx regions are included with every
`--trace-ml-api` run. List or filter them at analyze time with
`--list-operators user` and `--operator user:PATTERN`. That keeps the region
and nested GPU work.
To keep only some kernels or dispatches from an already collected profile,
use `-k` or `-d`.
