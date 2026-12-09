# Waitcheck

Waitcheck is an object-code checker for AMDGPU wait hazards. It treats the final
encoded instruction stream as the contract: if a kernel generator emits ISA
directly, there is no LLVM MIR state to preserve or consult. Waitcheck inspects
final HSA code objects and reports missing or too-weak waits in the program that
the hardware will execute.

It is intended for two workflows:

- `rj_waitcheck`, an offline CLI for code objects, HIP fat binaries, and
  recursive corpus sweeps.
- `librocjitsu_waitcheck_hooks.so`, a ROCR HSA tools library that checks the
  final code-object reader passed to the runtime loader.

The HSA tool indexes ordinary AMDHSA kernel descriptors. Metadata-only
variants and descriptorless entrypoints are outside its automatic discovery.
For a known descriptorless entrypoint, use the offline command with
`--kernel-entry` and `--wave-size`. By default, the CLI labels any hazards as
provisional and exits with status 2 because the register allocation is unknown.
Sweep totals and JSONL reports exclude these findings.

The LLVM parity map is used as a regression checklist for known wait patterns,
not as a requirement that kernels came from LLVM. See
[`../waitcheck-llvm-parity.md`](../waitcheck-llvm-parity.md).

A pending memory result protects its physical destination from reads and
unordered writes until the corresponding completion wait. This also applies
when that register held a value before the load or is overwritten by VALU while
the load is pending. In particular, CDNA3/4 do not get a separate readable or
writable register generation in the checker. Same-class ordered VMEM writes
and supported nonoverlapping D16 halves retain their specific ordering rules.
Static analysis conservatively retains pending registers across EXEC changes;
it does not prove that arbitrary divergent lane masks are disjoint.

On RDNA3 and RDNA3.5, VALU can require a wait even when it accesses
different lanes of a pending VMEM or DS destination. The checker retains
the warning if any lane of the operand can be accessed. When a parity
check requires proof of physical overlap, a disjoint access leaves that
proof unresolved. Ordinary vector
moves under empty EXEC access no lanes. READFIRSTLANE can still select
lane zero. This conservative policy follows
[Mesa's GFX11 compiler guidance](https://gitlab.freedesktop.org/mesa/mesa/-/commit/88f6d7f4bdf90bcfdb17e4aadddec3c855a12b13).

## Support Matrix

The offline CLI and HSA tools hook support the targets below. The validation column records the available workload qualification.

| Target | ISA family | Validation |
|---|---|---|
| `gfx942` | CDNA3 | PyTorch corpus |
| `gfx950` | CDNA4 | PyTorch corpus, Tensile, IREE |
| `gfx1100` | RDNA3 | PyTorch corpus |
| `gfx1150` | RDNA3.5 | PyTorch corpus |
| `gfx1151` | RDNA3.5 | Focused tests |
| `gfx1200` | RDNA4 | Focused tests |
| `gfx1201` | RDNA4 | PyTorch corpus |
| `gfx1250` | CDNA5 | PyTorch corpus |
| `gfx1251` | CDNA5 | Focused tests |

The code-object parser and C API target enum also recognize `gfx90a`, but the
public waitcheck entry points do not admit that target in this release. They
return `ROCJITSU_STATUS_INVALID_CODE_OBJECT` while preserving the inferred
target in the result. Older targets in the 28-target November qualification
were checked through the explicit-architecture analysis adapter; that coverage
does not extend the installed CLI or HSA hook support matrix above.

The LLVM parity map identifies the PyTorch snapshots and the findings from those sweeps.

## Build from Source

From a `rocm-systems` checkout containing this guide, with Git, CMake, Ninja,
and a compatible ROCm SDK installed at `ROCM_PATH`, build waitcheck:

```sh
cd emulation/rocjitsu
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DROCM_PATH="$ROCM_PATH" \
  -DCMAKE_PREFIX_PATH="$ROCM_PATH"
cmake --build build --target rj_waitcheck rocjitsu_waitcheck_hooks rocjitsu_waitcheck
```

This produces `build/tools/rj_waitcheck` and
`build/lib/rocjitsu/src/rocjitsu/hooks/librocjitsu_waitcheck_hooks.so`, plus the
programmatic API in `build/lib/rocjitsu/librocjitsu_waitcheck.so`. See
[`../building.md`](../building.md) for prerequisites and other build options.

## Quick Start: gfx1250

Waitcheck finds missing AMDGPU wait synchronization in final kernel ISA. It is
not a general shared-memory data-race detector. Offline checking does not need a
GPU; dispatch-lazy checking requires a gfx1250 system on which the application
can run.

Run these commands from the `emulation/rocjitsu` directory used above, then
name the two build products for the examples:

```sh
WAITCHECK="$PWD/build/tools/rj_waitcheck"
WAITCHECK_HOOK="$PWD/build/lib/rocjitsu/src/rocjitsu/hooks/librocjitsu_waitcheck_hooks.so"
```

### HIP C++

This deliberately malformed kernel loads an SGPR and consumes it without the
required wait. The inline assembly keeps LLVM from repairing the hazard:

```cpp
#include <hip/hip_runtime.h>

__global__ void missing_wait() {
  asm volatile("s_load_dword s4, s[0:1], 0\n\t"
               // Deliberately missing: "s_wait_kmcnt 0\n\t"
               "s_mov_b32 s5, s4" ::: "s4", "s5", "memory");
}

int main() {
  missing_wait<<<1, 1>>>();
  return hipDeviceSynchronize();
}
```

Save it as `missing_wait.hip`, compile it for gfx1250, and check the embedded
device code offline:

```sh
amdclang++ -O2 -x hip --offload-arch=gfx1250 missing_wait.hip -o missing_wait
"$WAITCHECK" ./missing_wait --target gfx1250
```

To check only kernels that the program actually dispatches, run the same binary
with the HSA tool loaded. Each kernel is checked immediately before its first
dispatch and then cached:

```sh
HSA_TOOLS_DISABLE_REGISTER=1 \
HSA_TOOLS_LIB="$WAITCHECK_HOOK" \
DEBUG_CLR_AQL_DEV_QUEUE=0 \
ROCJITSU_WAITCHECK_MODE=dispatch \
ROCJITSU_WAITCHECK_FAIL=1 \
ROCJITSU_WAITCHECK_SUMMARY=1 \
  ./missing_wait
```

### PyTorch

Install the gfx1250 nightly wheel in a virtual environment:

```sh
uv venv --python 3.12 .venv-gfx1250
source .venv-gfx1250/bin/activate
uv pip install --prerelease allow \
  --index-url https://rocm.nightlies.amd.com/whl-multi-arch/ \
  amd-torch-device-gfx1250 numpy
```

For an offline check of every gfx1250 kernel shipped in the installation:

```sh
TORCH_DIR=$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')
"$WAITCHECK" "$TORCH_DIR" --exhaustive --target gfx1250 \
  -j12 --progress --max-diagnostics 32
```

For a fast, dispatch-lazy check of only the PyTorch operations in one workload:

```sh
HSA_TOOLS_DISABLE_REGISTER=1 \
HSA_TOOLS_LIB="$WAITCHECK_HOOK" \
DEBUG_CLR_AQL_DEV_QUEUE=0 \
ROCJITSU_WAITCHECK_MODE=dispatch \
ROCJITSU_WAITCHECK_FAIL=1 \
ROCJITSU_WAITCHECK_SUMMARY=1 \
  python -c 'import torch; x=torch.randn(1024, device="cuda"); print(torch.sin(x).sum().item())'
```

Exit status `0` means no hazards were found. Offline status `4` means at least
one hazard was found. With `ROCJITSU_WAITCHECK_FAIL=1`, lazy mode stops before
dispatching a kernel with a reported hazard; use `0` to report and continue.
Dispatch mode needs host-memory AQL rings, selected above with
`DEBUG_CLR_AQL_DEV_QUEUE=0`. Use eager mode for a workload that requires
device-memory rings.

### Reading a Diagnostic

A diagnostic names the required wait, the register being reused, and the
producer and consumer instructions. Offline output looks like:

```text
missing_wait:gfx1250[0]:.text+0x10: missing s_wait_kmcnt 0 before use of s4
  producer .text+0x8: s_load_b32 s4, s[0:1], 0x0
  consumer .text+0x10: s_mov_b32 s5, s4
```

The HSA tool reports the same information with a `rocjitsu-waitcheck:` prefix
and includes the dispatched kernel name. The `.text` offsets can be passed to
`llvm-objdump -d` when a larger ISA window is needed.

## Programmatic C API

Kernel generators and compilers that already hold a final HSA code object in
memory can check it before publishing or loading it. The call is synchronous,
uses only its calling thread, and infers the GPU target from the ELF header.
Independent calls may run concurrently on different threads:

```c
#include <rocjitsu/analysis/rj_waitcheck.h>

#include <stdio.h>

static void report(const rj_waitcheck_diagnostic_t *diagnostic, void *unused) {
  (void)unused;
  fprintf(stderr, "%s: %s\n",
          rj_waitcheck_diagnostic_code_name(diagnostic->code),
          diagnostic->message);
}

int validate_code_object(const void *bytes, size_t size) {
  rj_waitcheck_options_t options;
  if (rj_waitcheck_options_init(&options, sizeof(options)) != ROCJITSU_STATUS_SUCCESS)
    return -1;
  options.diagnostic_callback = report;

  rj_waitcheck_result_t result;
  if (rj_waitcheck_result_init(&result, sizeof(result)) != ROCJITSU_STATUS_SUCCESS)
    return -1;
  rj_status_t status = rj_waitcheck_analyze(bytes, size, &options, &result);
  if (status != ROCJITSU_STATUS_SUCCESS)
    return -1; /* Malformed, unsupported, or incompletely analyzed object. */
  return result.passed ? 0 : 1;
}
```

`rj_waitcheck_analyze()` always checks every kernel in the code object; no
environment variable or sentinel value is involved. To analyze one `.text`
entry, call `rj_waitcheck_analyze_kernel()` with its byte offset. It checks
all wave modes at that entry and conservatively merges same-wave descriptor
aliases. The input buffer
only needs to remain valid until the call returns. Options, results, and
callback diagnostics carry `struct_size` and `abi_version`; initialize each
caller-owned structure with its actual allocation size. A diagnostic includes
`kernel_name` and `kernel_entry_offset` when `has_kernel` is nonzero;
`kernel_name` is otherwise null. `result.target` records
the inferred ISA target. `diagnostic.code` is a stable machine-readable reason;
the English `message` is explanatory text and should not be parsed.

Interpret `diagnostic.counter` using `result.target`. The legacy targets map
the public counter slots to combined wait fields:

| Targets | `LOAD` | `STORE` | `DS` | `EXP` |
| --- | --- | --- | --- | --- |
| `gfx90a`, `gfx942`, `gfx950` | `vmcnt` (also stores, samples, BVH) | No separate field | `lgkmcnt` (also scalar memory) | `expcnt` |
| `gfx1100`, `gfx1150`, `gfx1151` | `vmcnt` (also samples, BVH) | `vscnt` | `lgkmcnt` (also scalar memory) | `expcnt` |
| `gfx1200` and newer | `loadcnt` | `storecnt` | `dscnt` | `expcnt` |

On gfx12, scalar memory uses the separate `KM` (`kmcnt`) slot; samples and BVH
also have separate slots. The counter identifies a wait field, not whether an
instruction accessed scalar memory, LDS, or another memory space.

A hazard is not an API failure: the call returns `ROCJITSU_STATUS_SUCCESS`,
sets `result.passed` to zero, and reports structured producer/consumer
diagnostics through the callback. `result.diagnostics_observed` is complete
when analysis finishes, even with limited or disabled callback delivery.
`result.diagnostics_truncated` indicates omitted diagnostic details or early
termination. Only early termination (`result.stopped_early`) makes the observed
count a lower bound. The CLI and hooks likewise preserve exact totals when
diagnostic details are capped. `rj_waitcheck_options_init()` selects unlimited
callback caps; set
`max_diagnostics` or `max_counter_parity_diagnostics` to zero to collect counts
without delivering callbacks.
Link the installed dedicated library with `-lrocjitsu_waitcheck`.

`librocjitsu_waitcheck.so.1` contains only the decode and analysis path. It does
not initialize ROCR or the rocJITsu VM, install atexit handlers, or create
background threads. After all analysis calls and callbacks have returned, it is
safe to discard borrowed strings and repeat `dlopen` / analysis / `dlclose`.
No process or thread-local analysis state is retained across unload. The C API
also remains available from the full `librocjitsu.so` for compatibility, but
consumers that need this unload contract should use the dedicated library.

## Offline CLI

Analyze one input:

```sh
build/tools/rj_waitcheck path/to/input.co
```

Select a target and code-object index when an executable contains multiple
device images:

```sh
build/tools/rj_waitcheck app_or_fatbin --target gfx1250 --code-object-index 0
```

List supported code objects in an input:

```sh
build/tools/rj_waitcheck app_or_fatbin --list-code-objects
```

Sweep a directory or corpus:

```sh
build/tools/rj_waitcheck path/to/corpus \
  --recursive --all-code-objects --skip-unsupported --no-fail \
  --max-diagnostics 0 --stop-after-first-diagnostic --summary-only
```

Require a complete target-specific sweep, suitable for an installed PyTorch
tree or another release corpus:

```sh
build/tools/rj_waitcheck /path/to/site-packages/torch \
  --exhaustive --target gfx1250 --summary-only -j16 --slowest-kernels 10
```

Preserve every diagnostic from an exhaustive sweep as machine-readable JSONL:

```sh
build/tools/rj_waitcheck /path/to/site-packages/torch \
  --exhaustive --target gfx1250 --summary-only --no-fail -j12 \
  --diagnostics-jsonl gfx1250-diagnostics.raw.jsonl
```

`--diagnostics-jsonl` records the input, code-object index, kernel name and
entry point, producer and consumer instructions, and a replay command. It
disables diagnostic retention limits and cannot be combined with
`--max-diagnostics` or `--stop-after-first-diagnostic`. It requires
`--all-code-objects` or `--exhaustive`.

`--exhaustive` implies `--recursive --all-code-objects`. Files that do not
contain the selected target are ignored. A selected object that cannot be
decoded or fully analyzed causes an analysis error and makes the command
fail. The final summary reports completed and discovered counts as
`code-objects=C/D kernels=C/D`. Descriptors that share an entry and wave
size count as one group. Rejected descriptors count as unchecked. A complete
sweep has matching counts and `analysis-errors=0`. Exhaustive mode rejects
`--skip-unsupported` and `--stop-after-first-diagnostic`. When standard error
is a terminal, it first counts the selected objects and groups, then shows
progress. Use `--progress` or `--no-progress` to override this behavior.

The CLI scans input files in sequence. Within each input, ordinary sweeps
interleave batches of up to four kernel groups from different code objects.
Each batch reuses an analyzer and decoder. With `--diagnostics-jsonl`, each
group gets its own task. Objects without a complete descriptor inventory and
scans using `--stop-after-first-diagnostic` use one task per object.

`-j N` sets the worker limit, from 1 (default) to 16. Workers can process
batches from the same object concurrently. Counter parity keeps all groups
of an object in one task, even with JSONL output. Increasing `-j` can speed
up a parity sweep only when the same input contains multiple objects.
`--slowest-kernels N` reports each of the N slowest kernels with its wall
time, input, target, code-object index, name and entry offset.

### Audit LLVM-emitted counter strength

For intact kernels known to come from an LLVM-based compiler pipeline,
counter-parity mode compares each emitted counter value with waitcheck's
pre-wait requirement in the same analysis pass:

```sh
build/tools/rj_waitcheck /path/to/llvm-produced-code-objects \
  --target gfx950 --exhaustive --check-counter-parity \
  --counter-parity-jsonl gfx950-counter-parity.jsonl \
  --diagnostics-jsonl gfx950-hazards.jsonl \
  --summary-only --progress -j12 --slowest-kernels 20 --no-fail
```

Lower counter values are stronger. If the model requires `N` but LLVM emitted
`M` with `N > M`, LLVM waited more strongly than waitcheck believes necessary;
that is an under-accounting and potential false-negative candidate. Exact
agreement is counted separately. Stronger emitted waits for which final ISA has
no attributable dependency are retained as unmodeled rows rather than treated
as agreement. Do not use generated assembly merely assembled by LLVM as the
oracle—the generator, not LLVM, selected those waits.

A single wait in a shared device helper can protect several callers. To
compare their requirements, parity retains the object's findings until all
groups have been analyzed. Lossless JSONL output may therefore hold findings
from the entire object in memory before writing them. For an
ABI entry or return wait, one reachable caller requiring the emitted value
establishes exact agreement for the native field. If bounded lookahead cannot
resolve the count across the other callers, the diagnostic identifies the ABI
boundary and the incomplete search. A concrete weaker register threshold also
records the ABI obligation.

The JSONL record includes a stable catalog key, kernel identity, normalized
counter values, producer/consumer evidence, and a replay command. See the
[`LLVM parity map`](../waitcheck-llvm-parity.md) for the full contract, corpus
inventory command, current finding classes, and triage requirements.

Useful options:

| Option | Meaning |
| --- | --- |
| `--target gfx942|gfx950|gfx1100|gfx1150|gfx1151|gfx1200|gfx1201|gfx1250|gfx1251` | Select one supported target from an executable input. |
| `--code-object-index N` | Select the Nth code object for the selected target. |
| `--kernel-entry OFFSET --wave-size 32|64` | Analyze descriptors at one `.text` entry and wave size. Omitting `--wave-size` checks every wave mode. Descriptors sharing both fields may still have different register allocations; offline analysis conservatively groups them, while dispatch mode checks the exact launched descriptor. |
| `--wave-size 32|64` | With `--kernel-entry`, provide the wave size for an executable entry without descriptors, or select one descriptor wave mode. Descriptor-backed entries keep their recorded wave size. |
| `--all-code-objects` | Analyze all supported code objects in each input. |
| `--list-kernels` | List selected code objects and their individual kernel descriptors as JSONL. A rejected descriptor fails the listing unless `--skip-unsupported` is set, in which case the object is omitted. |
| `--recursive` | Expand directory inputs into recursive file sweeps. |
| `--exhaustive` | Strict target-specific recursive sweep with code-object and kernel completeness totals. Requires `--target`. |
| `--progress` | Show exhaustive kernel progress even when standard error is not an interactive terminal. |
| `--no-progress` | Disable exhaustive kernel progress, including on an interactive terminal. |
| `-j N`, `--jobs N` | Use up to N workers within each input. Parity uses one task per object. The default is 1 and the maximum is 16. |
| `--slowest-kernels N` | Report the N slowest kernels after an all-code-object or exhaustive sweep. |
| `--diagnostics-jsonl PATH` | Losslessly write one JSON object per retained per-kernel diagnostic. Requires `--all-code-objects` or `--exhaustive`. |
| `--check-counter-parity` | Compare intact emitted wait fields with waitcheck's pre-wait counter requirements. |
| `--counter-parity-jsonl PATH` | Enable counter parity and write all modeled under-accounting and unmodeled emitted-wait findings as JSONL. |
| `--skip-unsupported` | Skip unparsable inputs, inputs with no supported code object, or unsupported analysis failures. Analysis still reports hazards from completed groups. |
| `--max-cfg-event-mib N` | Limit pending-event storage per control-flow graph to N MiB (positive integer, default 512). Exceeding the limit makes the analysis incomplete. |
| `--max-diagnostics N` | Limit collected and printed diagnostics per code object. Use `0` to suppress diagnostic payloads while preserving counts. |
| `--stop-after-first-diagnostic` | Stop each code object after the first observed hazard. Useful for large sweeps. |
| `--summary-only` | Print only final batch totals. |
| `--no-fail` | Return success even when hazards are reported. Useful for measurement runs. |

If a large kernel exceeds the pending-event limit, try
`--max-cfg-event-mib 1024` with `-j1`. Each active worker has its own budget,
and other analysis data also consumes memory. Both JSONL replay commands
preserve a nondefault budget.

Exit codes:

- `0`: analysis succeeded and no hazards were found, or `--no-fail` was set.
- `1`: command-line usage error.
- `2`: input selection, parsing, or analysis error, including an incomplete
  `--exhaustive` sweep.
- `4`: one or more hazards were found.

## Generated Or Standalone Kernel Code

Waitcheck is a static checker. You do not need a matching GPU to analyze a
kernel; you only need the final AMDGPU code object, fat binary, or executable
that contains the code object. This makes it useful for code produced by kernel
generators, handwritten assembly, reduced reproducers, and compiler test cases.

If your build already leaves a loadable `.hsaco`, `.co`, HIP fat binary, or host
executable, run waitcheck on that artifact directly:

```sh
rj_waitcheck generated-kernels.hsaco --target gfx950 --max-diagnostics 64
```

If the artifact contains several AMDGPU images, list them first and select the
one you want:

```sh
rj_waitcheck generated-app --list-code-objects
rj_waitcheck generated-app --target gfx950 --code-object-index 0
```

If your generator emits AMDGPU assembly, assemble and link it into a code object
first. The exact command depends on the assembly format, but a typical flow is:

```sh
llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx950 \
  -filetype=obj generated-kernel.s -o generated-kernel.o
ld.lld -shared generated-kernel.o -o generated-kernel.hsaco
rj_waitcheck generated-kernel.hsaco --target gfx950 --max-diagnostics 64
```

The assembly must contain the normal AMDHSA kernel descriptor and metadata needed
to create a loadable code object. If your source is HIP or another high-level
language, use the compiler flags your build normally uses to keep the generated
code object or saved device binary, then pass that artifact to `rj_waitcheck`.

Use the diagnostic section offset with an AMDGPU-capable `llvm-objdump -d` to inspect the surrounding instructions.

## gfx950 Tensile E2E

The optional `rj_waitcheck_gfx950_tensile_e2e` target builds a small TensileLite
gfx950 corpus and checks both final loadable artifacts: the
`TensileLibrary_gfx950.co` library and its `Kernels.so-*.hsaco` sidecars:

```sh
ROCM_PATH=/path/to/rocm \
TENSILELITE_ROOT=/path/to/TensileLite \
PYTHON=/path/to/python \
cmake --build build --target rj_waitcheck_gfx950_tensile_e2e
```

The selected Python must have TensileLite's Python dependencies and `rocisa`
installed.

By default the target builds one GEMM config and one sparse GEMM config. Override
the list with colon-separated paths relative to the TensileLite root:

```sh
WAITCHECK_TENSILE_CONFIGS="Tensile/Tests/common/gemm/gfx950/bf16_cvt.yaml:Tensile/Tests/common/gradient/gfx950/bf16_gradient_bias.yaml" \
cmake --build build --target rj_waitcheck_gfx950_tensile_e2e
```

This target intentionally skips Tensile intermediate `.o` files. The library
`.co` is a loadable ELF code object (and is named by Tensile's generated client
configuration), so waitcheck analyzes it rather than treating it as a container.
Waitcheck analyzes each kernel entry point independently so large generated
libraries do not retain whole-library CFG state in memory at once.

For a library with many descriptors, use `rj_waitcheck --list-kernels` to obtain one
entry offset and reproduce the runtime-sized analysis directly:

```sh
rj_waitcheck libtorch_hip.so --target gfx950 --code-object-index 76 \
  --kernel-entry 0x25d400
```

## Runtime HSA Tool

Load the checker through ROCR's HSA tools interface:

```sh
HSA_TOOLS_DISABLE_REGISTER=1 \
HSA_TOOLS_LIB="$PWD/build/lib/rocjitsu/src/rocjitsu/hooks/librocjitsu_waitcheck_hooks.so" \
  DEBUG_CLR_AQL_DEV_QUEUE=0 \
  ROCJITSU_WAITCHECK_FAIL=1 \
  ./app
```

`HSA_TOOLS_DISABLE_REGISTER=1` selects the environment-driven HSA tools path on
ROCR builds that also support rocprofiler registration. Without it, a successful
registration path can take precedence over `HSA_TOOLS_LIB`.

Environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `ROCJITSU_WAITCHECK` | `1` | Set to `0` to disable checking while leaving the HSA tool loaded. |
| `ROCJITSU_WAITCHECK_MODE` | `dispatch` | `dispatch` checks a kernel immediately before its first AQL dispatch and caches the result. `eager` exhaustively checks every kernel when its code object is loaded. |
| `ROCJITSU_WAITCHECK_FAIL` | `0` | Set to `1` to stop on a missing wait. Dispatch mode aborts before submitting the bad packet; eager mode and dispatch mode with a queue requiring eager checks reject a hazardous reader before ROCR loads it. A post-load image mismatch aborts the process before freeze because the loaded image cannot be rolled back. |
| `ROCJITSU_WAITCHECK_SUMMARY` | `0` | Set to `1` to print load/dispatch/check/cache/pass/hazard counters at shutdown or process exit. |

The tool prints diagnostics to stderr. With `ROCJITSU_WAITCHECK_FAIL=0`, it
reports each selected kernel's hazards once and submits the packet. Dispatch
mode indexes descriptors at load, maps them to runtime `kernel_object` values
after executable freeze, and does not decode or build a CFG until the kernel is
actually submitted. This keeps large PyTorch and Tensile code objects from
paying whole-library analysis costs. Use `ROCJITSU_WAITCHECK_MODE=eager` for
load-only validation or when the application never creates an interceptable
HSA queue.

With `ROCJITSU_WAITCHECK_FAIL=1`, both modes reject file reader creation if the
hook cannot copy the file or the requested file range. When the loader reports a
shorter image, the hook permits omitted trailing zeros only if all ELF headers,
file-backed sections and segment data fit in the reported image.

After a successful load, the hook verifies the selected image against the
reader bytes it checked. For a memory reader it only reads the reader-owned
buffer; a different loader memory base may point to expired storage and is
reported as unavailable without dereferencing it. For a file reader, ROCr
currently reports a private file mapping as a memory base. The hook checks
that mapping's file identity and offset, then reads it through procfs and
compares it with the analyzed snapshot. This check requires one readable
private mapping to cover the image. A runtime that reports file storage is
checked through a fresh file snapshot. If procfs access fails, the mapping
cannot be verified, or another loader layer substitutes an image, the hook
discards the pending dispatch mapping and reports that checking is unavailable.
With `ROCJITSU_WAITCHECK_FAIL=1`, the process aborts before freeze because
ROCr may already have published symbols from the selected image. Eager mode
and dispatch mode with an
active cooperative queue can conservatively reject a hazardous caller reader
before a later loader layer substitutes it; that diagnostic describes the
caller reader, not the selected image.

If a preceding HSA tool owns a queue, the hook preserves that tool's
create/destroy chain and packet interceptors. It checks already loaded kernels
when the queue is created and checks future loads for the same agent eagerly.
This also applies when the preceding tool wraps only the AMD intercept-queue
creator. An explicit AMD intercept-queue request calls that saved creator and
retains its returned intercept queue. Descriptor queues requesting device-memory
placement keep their original queue and use the same eager fallback. With
`ROCJITSU_WAITCHECK_FAIL=1`, device-memory queue creation is rejected, and any
fallback queue with a known hazard is rejected before it is returned to the
application.

## How It Works

The checker parses `AmdGpuCodeObject` images and analyzes executable kernel
entry points. It decodes instructions, builds basic blocks, runs a forward
dataflow analysis over the object-code CFG, tracks outstanding wait-counter
events, and reports a diagnostic when a later instruction uses, overwrites,
orders after, or ends the program before the relevant event has been waited on
strongly enough.

This is intentionally an ISA-level analysis. For final-code wait hazards, the
encoded instructions plus target features are the source of truth. Compared to
an LLVM MC-level view, missing fidelity is an engineering issue in the RocJITsu
ISA metadata, not a fundamental limitation of analyzing encoded ISA. Metadata
such as explicit operands, implicit operands, instruction classes, wait-counter
effects, embedded wait fields, branch targets, and target predicates can be
generated or added to the ISA layer.

The runtime tool patches these core API table entries through chain-safe
`OnLoad`/`OnUnload` callbacks:

- `hsa_code_object_reader_create_from_memory`
- `hsa_code_object_reader_create_from_file`
- `hsa_code_object_reader_destroy`
- `hsa_executable_load_agent_code_object`
- `hsa_executable_freeze`
- `hsa_queue_create` and `hsa_queue_destroy`

In the default dispatch mode it also wraps `hsa_amd_queue_intercept_create`
and `hsa_amd_queue_create`. It patches AMD loader extension tables returned
through `hsa_system_get_extension_table` and
`hsa_system_get_major_extension_table`, including
`hsa_ven_amd_loader_code_object_reader_create_from_file_with_offset_size`.
Reader creation records the backing bytes. Dispatch mode indexes kernel
descriptors at executable load and analyzes a kernel on its first AQL dispatch;
unused kernels are not checked. Set `ROCJITSU_WAITCHECK_MODE=eager` to analyze
the entire object at executable load.

The current analyzer models gfx942/CDNA3, gfx950/CDNA4, gfx1100/RDNA3,
gfx1150/gfx1151/RDNA3.5, gfx1200/gfx1201/RDNA4, and gfx1250/gfx1251/CDNA5
object-visible wait behavior including:

- split `loadcnt`, `storecnt`, `dscnt`, `kmcnt`, `samplecnt`, `bvhcnt`, and
  `expcnt` hazards;
- out-of-order RDNA4 scalar-memory completion, which requires `kmcnt(0)` for
  dependencies on a particular SMEM result;
- `s_waitcnt` and combined gfx12 wait encodings;
- `s_wait_alu` depctr hazards for `depctr_vm_vsrc`, `depctr_va_sdst`,
  `depctr_va_vcc`, and `depctr_sa_sdst`;
- DSDIR embedded `wait_vm_vsrc` and `wait_va_vdst` fields;
- VINTERP embedded `wait_exp`;
- gfx1250 `s_set_vgpr_msb` high-VGPR bank selection;
- CFG joins, skipped paths, and loop-carried hazards;
- legacy CDNA3/CDNA4 VMcnt/LGKMcnt/EXPcnt waits and RDNA3/RDNA3.5's separate
  VScnt;
- gfx1100 SOPK single-counter wait forms.

The `RjWaitcheck.LlvmKernel.*` tests compile the same ordinary HIP vector-add
kernel with AMD Clang for gfx942 and gfx1100 and require both resulting code
objects to scan clean. They also compile a deliberately wait-perturbed HIP
kernel for each target and require waitcheck to diagnose the missing
`s_waitcnt lgkmcnt(0)`. This keeps the cross-target validation on real
LLVM-produced code objects rather than synthetic ELF fixtures.

## Limitations

Waitcheck is a post-link object-code checker. It does not rewrite code and it
does not try to reconstruct an intermediate compiler representation. Its job is
to validate the final encoded program.

Known boundaries:

- Waitcheck can only reason from facts present in, or derivable from, final
  code-object bytes and target metadata.
- The analyzer is only as complete as RocJITsu's ISA metadata. Missing implicit
  operands, instruction-class flags, wait-counter effects, or target predicates
  can cause false negatives or false positives until the metadata is improved.
- Hazards whose architectural fix is instruction spacing, `s_nop`, or
  `s_delay_alu` are separate from wait-counter validation unless they also
  expose a final wait-like dependency.
- Compiler-specific questions such as whether LLVM preserved, removed, or
  intentionally avoided a redundant wait are not modeled. Correct final waits
  are accepted; missing final waits are reported.
- Targets outside gfx942/CDNA3, gfx950/CDNA4, gfx1100/RDNA3,
  gfx1150/gfx1151/RDNA3.5, gfx1200/gfx1201/RDNA4, and
  gfx1250/gfx1251/CDNA5 are out of scope for this prototype.
- Unsupported or undecodable code objects are analysis failures. For corpus
  measurement, use `--skip-unsupported`; for runtime enforcement, supported
  analysis failures fail only when `ROCJITSU_WAITCHECK_FAIL=1`.

## Tests

Focused validation:

```sh
ctest --test-dir build -R 'Waitcheck|RjWaitcheck' --output-on-failure
```

The main coverage lives in:

- `tests/analysis/waitcheck_test.cpp`
- `tests/tools/rj_waitcheck_smoke_test.cpp`
- `tests/tools/waitcheck_hooks_unit_test.cpp`
- `tests/hip_waitcheck_hazard_test.cpp`

The parity map records which LLVM waitcnt/hazard lit areas are represented by
object-code fixtures:

```sh
emulation/rocjitsu/docs/waitcheck-llvm-parity.md
```
