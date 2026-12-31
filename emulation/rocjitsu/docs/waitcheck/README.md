# Static wait checking

`rj_waitcheck` reports possible dependencies on unfinished operations in
compiled AMDGPU kernels. It works on final device ELFs, HIP bundles and host
ELFs that contain HIP bundles, including compressed bundles. By default it
checks every supported image in each file. Run `rj_waitcheck --help` for the
target list and options.

## Check a kernel

```sh
rj_waitcheck --target gfx942 bwd_hd64_dq_convert_fp16.co
```

In the gfx942 AITER kernel shipped with PyTorch on December 8, 2026, the
first two warnings identify these accesses.

```text
missing s_waitcnt lgkmcnt(1) before use of v12
  producer .text+0x2e0: ds_read_b32 v12, v14
  consumer .text+0x310: buffer_store_dword v12, v7, s[16:19], 0 offen
missing s_waitcnt lgkmcnt(0) before use of v13
  producer .text+0x2e8: ds_read_b32 v13, v15
  consumer .text+0x31c: buffer_store_dword v13, v7, s[16:19], 0 offen
```

The barrier between the LDS reads and buffer stores does not drain the
reads. A single `s_waitcnt lgkmcnt(0)` before these stores covers both.
The [PyTorch tracking issue](https://github.com/ROCm/rocm-systems/issues/18029#kernel-libraries)
links the code object and a [simulator](../memory-wait-diagnostics.md)
reproduction. A static warning describes a possible path. A runtime
warning identifies a conflict on a path the simulator executed.

The simulator's register checker can be quiet when a direct load into LDS
races with a DS read. Use the [race detector](../race-detector.md) to check
the executed LDS accesses. For a suspected missing workgroup barrier, use
the race detector or [ConSan](../consan.md) to check for conflicts between
waves.

## Sweep and replay

```sh
rj_waitcheck --exhaustive --target gfx942 --summary-only -j 4 \
  --diagnostics-jsonl hazards.jsonl --no-fail /path/to/kernels
rj_waitcheck --list-kernels --target gfx942 libkernels.so
rj_waitcheck --target gfx942 --code-object-index 0 \
  --kernel-entry 0x0 --wave-size 64 libkernels.so
```

Each JSONL warning includes `repro_argv` and `repro_command` with the input,
image index, entry offset and wave size. Descriptors with the same entry
and wave size are checked together. Check `code-objects` and `kernels` for
completed versus discovered counts. Recursive sweeps ignore unrelated files
and other targets. Unpack wheels and archives before scanning them.

The checker finds embedded HIP bundles by the `.hip_fatbin` section name.
If the host ELF has no section headers, a sweep can ignore it. Check the
original host ELF or the device code object directly.

- Exit `0` means the requested check completed with no hazards or with
  `--no-fail`. Exit `4` means it completed with hazards.
- Exit `1` means invalid arguments. Exit `2` means an input, output or
  analysis error, including incomplete coverage. Warnings from completed
  entries can still be useful. `--no-fail` never hides these errors.
- `--counter-parity-jsonl waits.jsonl` reports waits stronger than the model
  requires or with no modeled dependency. These findings do not change the
  hazard exit code. Some waits enforce ordering the checker cannot infer.
- Use `--assume-trap-two-aborts` only if `s_trap 2` cannot resume. The
  default follows possible fallthrough. Replay commands preserve the assumption.

## Check a device ELF in memory with the experimental C API

The `rj_experimental_waitcheck_*` API may change or be removed without notice.
Source and binary compatibility across releases are not guaranteed.

Link with `-lrocjitsu_waitcheck`. This example returns the same status codes
as the CLI for a complete check or an analysis error.

```c
#include <rocjitsu/analysis/rj_waitcheck.h>

int check_elf(const void *image, size_t size) {
  rj_experimental_waitcheck_result_t result;
  if (rj_experimental_waitcheck_result_init(&result, sizeof(result)) != ROCJITSU_STATUS_SUCCESS)
    return 2;
  if (rj_experimental_waitcheck_analyze(image, size, NULL, &result) != ROCJITSU_STATUS_SUCCESS)
    return 2;
  return result.passed ? 0 : 4;
}
```

To receive diagnostics through callbacks, initialize
`rj_experimental_waitcheck_options_t` with `rj_experimental_waitcheck_options_init`.
Use `rj_experimental_waitcheck_analyze_kernel` to restrict analysis to a
byte offset in `.text`. The public header documents the result fields and
callback lifetimes.
