---
myst:
    html_meta:
        "description": "Reference for the rocjitsu waitcheck hazard analyzer, covering CLI invocation, supported architectures, hazard classes, report format, exit codes, and limitations."
        "keywords": "rocjitsu, waitcheck, hazard, s_waitcnt, wait counter, AMD, ROCm, GPU, code object, static analysis"
---

# waitcheck hazard analyzer reference

waitcheck is a static object-code checker for AMDGPU wait hazards, distributed with rocjitsu. It analyzes final HSA code objects and reports missing or too-weak waits in the encoded instruction stream. waitcheck operates at the ISA level: the encoded instructions plus target features are the source of truth.

For a guided walkthrough, see [Analyze a code object for wait hazards with waitcheck](/tutorials/waitcheck-analyze-code-object.md).

## Offline CLI

The `rj_waitcheck` command accepts final AMDGPU ELF code objects, standalone
HIP offload bundles (including compiler-produced `.bundle` files), host ELF
files containing HIP bundles, and directory trees of those files. Use
`--exhaustive` to check every matching device image in a bundle.

### Invocation

``` text
rj_waitcheck INPUT [options]
```

`INPUT` is a file path or a directory (when `--recursive` is used).

#### Single-file analysis

``` shell
rj_waitcheck path/to/input.co
```

Select a target and code-object index when an executable contains multiple device images:

``` shell
rj_waitcheck host_elf_or_code_object --target gfx1250 --code-object-index 0
```

List the code objects in an input:

``` shell
rj_waitcheck host_elf_or_code_object --list-code-objects
```

List exact kernel descriptors as JSONL, or extract AMDGPU ELFs for inspection:

``` shell
rj_waitcheck host_elf_or_code_object --list-kernels
rj_waitcheck host_elf_or_code_object --target gfx1250 --code-object-index 0 \
  --extract-code-object selected.co
rj_waitcheck host_elf_or_code_object --target gfx1250 \
  --extract-code-objects extracted/
```

#### Directory and corpus sweeps

``` shell
rj_waitcheck path/to/corpus \
  --recursive --all-code-objects --skip-unsupported --no-fail \
  --max-diagnostics 0 --stop-after-first-diagnostic --summary-only
```

Exhaustive target-specific sweep:

``` shell
rj_waitcheck /path/to/site-packages/torch \
  --exhaustive --target gfx950 --summary-only -j16 --slowest-kernels 10
```

Preserve every diagnostic as machine-readable JSONL:

``` shell
rj_waitcheck /path/to/site-packages/torch \
  --exhaustive --target gfx942 --summary-only --no-fail -j12 \
  --diagnostics-jsonl gfx942-diagnostics.raw.jsonl
```

### Options

| Option | Meaning |
| --- | --- |
| `--target TARGET` | Select a target from the supported architectures listed below. |
| `--code-object-index N` | Select the Nth code object for the selected target. |
| `--kernel-entry OFFSET` | Analyze each merged entry/wave group at this `.text` byte offset. Same-wave descriptors are conservatively grouped, including register allocation. Use `--wave-size` to select one wave mode. This flag cannot select an individual descriptor for a dispatch-specific check. When replaying `--list-kernels` output through the CLI, run once per unique `(kernel_entry, wavefront_size)` or `analysis_group_name`; exact descriptor rows can share one group. Offline callers iterating `waitcheck_kernels()` should pass each `WaitcheckKernelInfo` to the core overload. |
| `--wave-size 32\|64` | Select a descriptor wave size at `--kernel-entry`, or supply the wave size for a descriptorless entry. Requires `--kernel-entry`. Descriptorless entries remain incomplete because these options cannot establish their register allocation. Descriptors keep their encoded wave size. |
| `--all-code-objects` | Analyze all supported code objects in each input. |
| `--recursive` | Expand directory inputs into recursive file sweeps. |
| `--exhaustive` | Strict target-specific recursive sweep with code-object and kernel completeness totals. Requires `--target`. Implies `--recursive --all-code-objects`. |
| `--progress` | Show exhaustive kernel progress even when standard error is not an interactive terminal. |
| `--no-progress` | Disable exhaustive kernel progress, including on an interactive terminal. |
| `-j N`, `--jobs N` | Use up to N workers within each input's all-code-object analysis. Counter parity keeps each object on one worker. Inputs are scanned in sequence. Default is 1, maximum is 16. |
| `--slowest-kernels N` | Report the N slowest kernels after an all-code-object or exhaustive sweep. |
| `--diagnostics-jsonl PATH` | Losslessly write one JSON object per retained per-kernel diagnostic. Requires `--all-code-objects` or `--exhaustive`. |
| `--assume-trap-two-aborts` | End code-object control-flow paths at software trap ID 2. Use only after verifying that every analyzed wave will abort on this trap. The default preserves possible fallthrough. |
| `--check-counter-parity` | Compare encoded wait fields with modeled required counts. |
| `--counter-parity-jsonl PATH` | Enable counter parity and write its findings as JSONL. Requires `--all-code-objects` or `--exhaustive`. |
| `--skip-unsupported` | Skip unparsable inputs, inputs with no supported code object, or unsupported analysis failures. Hazards from completed entries in a partially analyzed object still appear in counts and output. |
| `--max-cfg-event-mib N` | Limit pending-event storage per control-flow graph to N MiB (positive integer, default 512). Exceeding the limit makes the analysis incomplete. |
| `--max-diagnostics N` | Limit collected and printed diagnostics per code object. Use `0` to suppress diagnostic payloads while preserving counts. |
| `--stop-after-first-diagnostic` | Stop each code object after the first observed hazard. |
| `--summary-only` | Print only final batch totals. |
| `--no-fail` | Return success even when hazards are reported. |
| `--list-code-objects` | List extractable code objects in the input and exit. |
| `--list-kernels` | List every exact kernel descriptor as JSONL and exit. A rejected descriptor fails the listing unless `--skip-unsupported` is set, in which case the object is omitted. The code-object row includes `kernel_count` for exact descriptors and `analysis_group_count` for merged entry/wave groups. Each descriptor row names its `analysis_group_name` and all `analysis_group_descriptor_vaddrs`; exhaustive summaries count groups. |
| `--extract-code-object PATH` | Write the selected AMDGPU ELF to `PATH` and exit. |
| `--extract-code-objects DIR` | Parse one input once, write each selected AMDGPU ELF to `DIR`, and emit its target, index, and path as JSONL. Existing files are reused only when their bytes match. |

Ordinary sweeps schedule up to four kernel groups per batch, or one with
`--diagnostics-jsonl`. Early stopping and incomplete descriptor inventories
use one task per object. Counter parity also uses one task per object to
combine the requirements of all entries that reach a shared wait. Increasing
`-j` cannot parallelize parity for a single object. With either JSONL
writer enabled, parity can retain a whole object's findings in memory.

## Programmatic C API

Kernel generators with a final HSA ELF image can include
`<rocjitsu/analysis/rj_waitcheck.h>` and link `librocjitsu_waitcheck`.
Initialize `rj_waitcheck_options_t` and `rj_waitcheck_result_t` with their
`_init` functions, then call `rj_waitcheck_analyze` with the image bytes. The
function returns a status; on success, `result.passed != 0` means the analyzed
code has no reported wait hazard. It does not abort the process. To check one
entry, call `rj_waitcheck_analyze_kernel` with its byte offset within `.text`.
See `docs/waitcheck/README.md` and the public header for a complete example.

## Supported architectures

waitcheck supports the following targets:

-   `gfx942` (CDNA3)
-   `gfx950` (CDNA4)
-   `gfx1100` (RDNA3)
-   `gfx1150` and `gfx1151` (RDNA3.5)
-   `gfx1200` (RDNA4)
-   `gfx1201` (RDNA4)
-   `gfx1250` and `gfx1251` (CDNA5)

See [Supported GPU architectures](/reference/supported-architectures.md) for the full list of architectures supported by rocjitsu.

## Hazard classes

The analyzer models the following wait-counter hazard classes on supported targets:

### Split wait-counter hazards

On GFX12 targets, the analyzer tracks split `loadcnt`, `storecnt`, `dscnt`, `kmcnt`, `samplecnt`, `bvhcnt`, and `expcnt` hazards.

### Legacy combined wait hazards

On CDNA3 and CDNA4, the analyzer tracks legacy `VMcnt`, `LGKMcnt`, and `EXPcnt` waits. On RDNA3, it additionally tracks the separate `VScnt`.

### Out-of-order scalar-memory completion

On RDNA4, scalar-memory operations can complete out of order. This requires `kmcnt(0)` for dependencies on a particular SMEM result.

### `s_wait_alu` dependency-counter hazards

The analyzer tracks `s_wait_alu` `depctr` hazards including `depctr_vm_vsrc`, `depctr_va_sdst`, `depctr_va_vcc`, and `depctr_sa_sdst`.

### Embedded wait fields

The analyzer recognizes embedded wait fields in `DSDIR` (`wait_vm_vsrc`, `wait_va_vdst`), `VINTERP` (`wait_exp`), and gfx1250 `s_set_vgpr_msb` high-VGPR bank selection.

### CFG-aware analysis

The forward dataflow analysis handles CFG joins, skipped paths, and loop-carried hazards.

A diagnostic is reported when a later instruction uses, overwrites, orders after, or ends the program before the relevant event has been waited on strongly enough.

## Report format

waitcheck prints analysis summaries and diagnostics to standard output. Progress and analysis errors are printed to standard error. Each diagnostic identifies the producer instruction, the consumer instruction, and the missing or too-weak wait between them. Locations are reported as section-relative offsets such as `.text+0xd1b44`.

With `--diagnostics-jsonl`, each diagnostic is written as one JSON object per line. Each record carries the exact input path, code-object index, producer and consumer instructions, and a replay command. Kernel name and entry point are present when the code object supplies a kernel descriptor.

When `--summary-only` is used, only final batch totals are printed. For `--exhaustive` sweeps, the summary reports completed versus discovered code objects and merged entry/wave groups as `code-objects=C/D kernels=C/D`. Rejected kernel descriptors count as unchecked. A complete sweep has matching counts and `analysis-errors=0`.

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Analysis succeeded and no hazards were found, or `--no-fail` was set. |
| `1` | Command-line usage error. |
| `2` | Input selection, parsing, or analysis error, including an incomplete `--exhaustive` sweep. |
| `4` | One or more hazards were found. |

## Runtime HSA tool

`librocjitsu_waitcheck_hooks.so` checks the final code-object reader passed to the ROCR runtime loader via HSA tools.

``` shell
HSA_TOOLS_DISABLE_REGISTER=1 \
HSA_TOOLS_LIB="build/lib/rocjitsu/src/rocjitsu/hooks/librocjitsu_waitcheck_hooks.so" \
  DEBUG_CLR_AQL_DEV_QUEUE=0 \
  ROCJITSU_WAITCHECK_FAIL=1 \
  ./app
```

`HSA_TOOLS_DISABLE_REGISTER=1` selects the environment-driven HSA tools path on ROCR builds that also support rocprofiler registration.

### Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `ROCJITSU_WAITCHECK` | `1` | Set to `0` to disable checking while leaving the HSA tool loaded. |
| `ROCJITSU_WAITCHECK_MODE` | `dispatch` | `dispatch` checks a kernel immediately before its first AQL dispatch and caches the result. `eager` exhaustively checks every kernel when its code object is loaded. |
| `ROCJITSU_WAITCHECK_FAIL` | `0` | Set to `1` to stop on a missing wait. Dispatch mode aborts before submitting a bad packet; eager mode and dispatch mode with a cooperative queue reject a hazardous load. A device-memory descriptor queue cannot be intercepted, so dispatch mode rejects its creation with `HSA_STATUS_ERROR_INVALID_QUEUE_CREATION`. Use eager mode for device-memory rings. |
| `ROCJITSU_WAITCHECK_SUMMARY` | `0` | Set to `1` to print load, dispatch, check, cache, pass, and hazard counters at shutdown or process exit. |

With `ROCJITSU_WAITCHECK_FAIL=1`, both modes reject file reader creation if the
hook cannot copy the file or the requested file range. When the loader reports a
shorter image, the hook permits omitted trailing zeros only if all ELF headers,
file-backed sections and segment data fit in the reported image.

In dispatch mode, descriptors are indexed at code-object load, mapped to runtime `kernel_object` values after executable freeze, and not decoded or analyzed until the kernel is actually submitted. This avoids whole-library analysis costs for large code objects. Use `ROCJITSU_WAITCHECK_MODE=eager` for load-only validation or when the application does not create an interceptable HSA queue.

For supported targets, whole-object analysis is incomplete if any defined kernel descriptor
cannot be indexed. In dispatch mode, the hook reports the missing descriptor at load and
rejects the load when `ROCJITSU_WAITCHECK_FAIL=1`. If the loader cannot supply a usable
runtime descriptor address after freeze, the hook checks the affected kernels eagerly. A
failed check in this case aborts the process when `ROCJITSU_WAITCHECK_FAIL=1`, because
the executable is already frozen.

When an earlier HSA tool owns a queue, dispatch mode checks every loaded code object eagerly for that queue's agent. ROCr invokes newer packet interceptors before older ones, so a later waitcheck callback could see a kernel before the earlier tool rewrites its packet. Hazardous loads are rejected before that queue can dispatch them when fail-closed mode is enabled.

The HSA tool discovers ordinary AMDHSA kernel descriptors. It does not
automatically discover metadata-only variants or descriptorless entrypoints.
For a known descriptorless entrypoint, use the offline command with
`--kernel-entry` and `--wave-size`. By default, the CLI labels any hazards as
provisional and exits with status 2 because the register allocation is unknown.
Sweep totals and JSONL reports exclude these findings.

## Known limitations

-   waitcheck validates final encoded programs. It does not rewrite code.
-   The analyzer is only as complete as the ISA metadata available to rocjitsu. Missing implicit operands, instruction-class flags, wait-counter effects, or target predicates can cause false negatives or false positives.
-   Hazards whose architectural fix is instruction spacing, `s_nop`, or `s_delay_alu` are separate from wait-counter validation unless they also expose a wait-like dependency.
-   AMDGPU relocatable device ELF objects (`ET_REL`) are rejected because they are not final loadable code objects. Host `.o` files containing final HIP code objects in `.hip_fatbin` are accepted.
-   Some kernels consist of a single `s_trap 2`. Without a known handler, a wave may resume through executable padding into a neighboring function. A normal ROCr abort handler prevents this path. An absent or returning handler, debugger intervention, or privileged execution on gfx1100 can invalidate the assumption. Verify the launch environment before using `--assume-trap-two-aborts`. The option applies to all selected code objects and affects both missing waits and counter parity. Summaries and JSONL reproduction commands record the assumption. Other trap IDs, branches around the trap, and independent entry points retain their usual analysis. The option does not change the HSA tool or raw instruction stream APIs.
-   Descriptorless entries cannot be checked completely without their register allocation, including when `--kernel-entry` and `--wave-size` are supplied.
-   On gfx942 and gfx950, missing `vmcnt` waits after direct loads to LDS are reported for contiguous DS reads and writes of one to four dwords when the first work-item accesses overlapping bytes in the entry block. This check uses a known M0 value at issue and an address from the initial work-item ID or a literal VGPR move. Other lanes, unresolved addresses, changes to EXEC, and transfers across blocks can leave conflicts undetected. A barrier alone does not establish an overlap.
-   Targets outside the supported set listed above are out of scope.
