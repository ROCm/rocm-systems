---
myst:
    html_meta:
        "description": "Reference for the rocjitsu waitcheck hazard analyzer, covering CLI invocation, supported architectures, hazard classes, report format, exit codes, and limitations."
        "keywords": "rocjitsu, waitcheck, hazard, s_waitcnt, wait counter, AMD, ROCm, GPU, code object, static analysis"
---

# waitcheck hazard analyzer reference

`rj_waitcheck` follows reachable instructions in final AMDGPU code objects.
It reports dependencies that may require a stronger wait. See
[Analyze a code object for wait hazards with waitcheck](/tutorials/waitcheck-analyze-code-object.md)
for a walkthrough.

## Offline CLI

Pass one or more final device ELFs, standalone HIP bundles or host ELFs
containing HIP bundles. Compressed bundles are supported. By default, the
checker analyzes every supported device image in each input. It skips
non-HIP entries in mixed bundles after checking their bounds. A dynamic
relocation that can change executable text or a kernel descriptor makes
the image incomplete. Retained static relocations do not change the loaded
bytes. JSONL input paths, kernel names and the executable path used in
replay commands must be valid UTF-8.

```shell
rj_waitcheck kernel.co
rj_waitcheck --list-kernels --target gfx950 libkernels.so
rj_waitcheck --target gfx950 --code-object-index 1 --kernel-entry 0x100 libkernels.so
rj_waitcheck --exhaustive --target gfx950 --summary-only -j 4 \
  --diagnostics-jsonl hazards.jsonl --no-fail /path/to/kernels
```

### Options

| Option | Meaning |
| --- | --- |
| `--target TARGET` | Select a GPU from the supported targets below. |
| `--code-object-index N` | Select one device image by its zero-based index for the target. |
| `--kernel-entry OFFSET` | Analyze one entry at this byte offset in `.text`. Specify one input and disambiguate images with the target and index. |
| `--wave-size N` | Select wave32 or wave64 at `--kernel-entry`, or supply the wave size for a descriptorless entry. |
| `--list-kernels` | List device images and exact descriptors as JSONL. The target and index can restrict the listing. |
| `--exhaustive` | Sweep files and directories recursively for one `--target`. Unrelated files and other targets are ignored. |
| `-j N`, `--jobs N` | Use up to N workers within each input, from 1 (default) to 16. |
| `--max-cfg-event-mib N` | Limit pending-event storage per control-flow graph to N MiB. The default is 512. Exceeding the limit makes the check incomplete. |
| `--max-diagnostics N` | Limit printed details per image. The default is 32. Zero preserves counts without details. Incompatible with JSONL output. |
| `--diagnostics-jsonl PATH` | Write all hazards from completed entries to a JSONL file. |
| `--check-counter-parity` | Compare emitted waits with modeled requirements. |
| `--counter-parity-jsonl PATH` | Enable that comparison and write its findings as JSONL. |
| `--assume-gfx101x-scalar-invalidations` | Treat operand-free `buffer_gl0_inv` and `buffer_gl1_inv` on gfx101x as independent of EXEC. |
| `--assume-trap-two-aborts` | End paths at `s_trap 2`. Use only if execution cannot resume. |
| `--summary-only` | Print final totals and suppress individual diagnostics on standard output. |
| `--no-fail` | Return success for hazards when analysis completed. |
| `--help`, `-h` | Show supported targets and options. |

Descriptors at the same entry and wave size form one analysis group with
conservative register allocation bounds. Listings retain the original
descriptors and identify each descriptor’s group. Code-object rows report
both `kernel_count` and `analysis_group_count`.

Counter parity looks for waits stricter than the modeled requirement or
without a modeled dependency. It needs all analyzed entries that reach a
shared wait, so it keeps each image on one worker. These findings are
advisory and do not affect the hazard count or exit code. With
`--kernel-entry`, the comparison covers only paths from that entry. A wait
that looks too strong there may be necessary for another entry. Check the
whole image before weakening a shared wait. Generated replay commands
preserve the scope of the original comparison. If some entries cannot be
checked, the CLI recovers ordinary hazards only for complete entry and wave
groups. The C API retains observed hazards but marks counter parity
indeterminate when analysis is incomplete or stops early.

## Experimental C API

The `rj_experimental_waitcheck_*` API may change or be removed without notice.
Source and binary compatibility across releases are not guaranteed.

Kernel generators with a final HSA ELF image can include
`<rocjitsu/analysis/rj_waitcheck.h>` and link `librocjitsu_waitcheck`.
Initialize `rj_experimental_waitcheck_options_t` and `rj_experimental_waitcheck_result_t`
with their `_init` functions, then call `rj_experimental_waitcheck_analyze`
with the image bytes. The return status indicates whether the analysis succeeded. On success,
`result.passed != 0` means the analyzed code has no reported wait hazard.
`result.target` uses the `rj_code_target_id_t` values from
`<rocjitsu/code/rj_code.h>`, including `ROCJITSU_CODE_TARGET_INVALID`
when the target cannot be identified.
To check one entry, call `rj_experimental_waitcheck_analyze_kernel` with its byte offset
within `.text`. The same limit on per-entry parity applies.
Callbacks must not throw. Allocation failure is fatal.
See `docs/waitcheck/README.md` and the public header for a complete example.

## Supported architectures

-   `gfx900`, `gfx906` and `gfx90c` (Vega, using the CDNA1 decoder)
-   `gfx908` (CDNA1), `gfx90a` (CDNA2), `gfx942` (CDNA3) and `gfx950` (CDNA4)
-   `gfx1010` through `gfx1012` (RDNA1)
-   `gfx1030` through `gfx1036` (RDNA2)
-   `gfx1100` through `gfx1103` (RDNA3)
-   `gfx1150` through `gfx1153` (RDNA3.5)
-   `gfx1200` and `gfx1201` (RDNA4)
-   `gfx1250` and `gfx1251` (CDNA5)

Several ELF machines share a decoder in the standalone CLI and C library.
The list does not extend simulator or translation support to those machines.

See [Supported GPU architectures](/reference/supported-architectures.md) for the full list of architectures supported by rocjitsu.

## Hazard classes

### Split wait-counter hazards

On GFX12 targets, the analyzer tracks split `loadcnt`, `storecnt`, `dscnt`, `kmcnt`, `samplecnt`, `bvhcnt`, and `expcnt` hazards.

### Legacy combined wait hazards

On gfx9, the analyzer tracks legacy `VMcnt`, `LGKMcnt`, and `EXPcnt` waits. On RDNA1 through RDNA3.5, it additionally tracks the separate `VScnt`.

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

waitcheck prints analysis summaries and diagnostics to standard output. Analysis errors are printed to standard error. Each diagnostic identifies the producer instruction, the consumer instruction, and the missing or too-weak wait between them. Locations are reported as section-relative offsets such as `.text+0xd1b44`.

With `--diagnostics-jsonl`, each diagnostic is written as one JSON object per line. Each record carries the exact input path, code-object index, producer and consumer instructions, and a replay command. Kernel name and entry point are present when the code object supplies a kernel descriptor.

When `--summary-only` is used, only final batch totals are printed. For `--exhaustive` sweeps, the summary reports completed versus discovered code objects and merged entry/wave groups as `code-objects=C/D kernels=C/D`. Rejected kernel descriptors count as unchecked. A complete sweep has matching counts and `analysis-errors=0`. Instruction and memory-event totals include each completed group once, even if the image is incomplete.

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Analysis completed and either found no hazards or used `--no-fail`. A successful listing also returns zero. |
| `1` | Command-line usage error. |
| `2` | Input selection, parsing, output, or analysis error, including incomplete coverage. |
| `4` | One or more hazards were found. |

## Known limitations

-   waitcheck validates final encoded programs. It does not rewrite code.
-   The analyzer is only as complete as the ISA metadata available to rocjitsu. Missing implicit operands, instruction-class flags, wait-counter effects, or target predicates can cause false negatives or false positives.
-   Each supported architecture has its own subset of software spacing rules. Optional scheduling hints do not substitute for a mandatory dependency wait.
-   AMDGPU relocatable device ELF objects (`ET_REL`) are rejected because they are not final loadable code objects. Host `.o` files containing final HIP code objects in `.hip_fatbin` are accepted.
-   Host ELF discovery requires the `.hip_fatbin` section header. After `llvm-objcopy --strip-sections`, the host can still contain device code but count as `ignored` in a sweep. Check the original host ELF or the device code object.
-   Software trap ID 2 can have a fallthrough path. When `--assume-trap-two-aborts` is enabled, summaries and JSONL replay commands record the assumption. Independent entry points and other trap IDs keep their usual analysis.
-   Descriptorless code lacks register allocation bounds. With an explicit entry and wave size, the CLI can print provisional warnings. It returns `2` and excludes these warnings from counts and JSONL.
-   Completed entries in a partially analyzed object can still contribute warnings. Their count is a lower bound. Recovering those warnings does not establish parity for shared waits.
-   On gfx942 and gfx950, missing `vmcnt` waits after direct loads to LDS are reported for contiguous DS reads and writes of one to four dwords when the first work-item accesses overlapping bytes in the entry block. This check uses a known M0 value at issue and an address from the initial work-item ID or a literal VGPR move. Other lanes, unresolved addresses, changes to EXEC, and transfers across blocks can leave conflicts undetected. A barrier alone does not establish an overlap.
-   Targets outside the supported set listed above are out of scope.
