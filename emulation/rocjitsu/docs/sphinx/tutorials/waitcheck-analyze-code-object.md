---
myst:
    html_meta:
        "description": "Step-by-step tutorial for analyzing an AMDGPU code object for wait hazards using the rocjitsu waitcheck tool."
        "keywords": "rocjitsu, waitcheck, wait hazard, s_waitcnt, AMDGPU, code object, ROCm, static analysis"
---
# Analyze a code object for wait hazards with waitcheck

A kernel may read or overwrite a register while an earlier operation is
still in flight. `rj_waitcheck` traces these dependencies through the
compiled kernel and reports the wait needed at each conflict.

## Compile and check one kernel

From `emulation/rocjitsu`, with `hipcc` and `rj_waitcheck` on your path, compile
the vector addition example for gfx950.

```bash
hipcc -O2 --offload-arch=gfx950 -c tests/kernels/vector_add.hip -o vector_add.o
rj_waitcheck --target gfx950 vector_add.o
```

The host object contains a final AMDGPU device image. A complete, clean
check reports `diagnostics=0` and exits with status `0`.

The following test kernel deliberately omits a wait. The checker exits
with status `4`.

```bash
hipcc -O2 --offload-arch=gfx942 -c tests/kernels/waitcheck_missing_wait.hip -o hazard.o
rj_waitcheck --target gfx942 hazard.o
```

## Read and replay a warning

Look for `missing s_waitcnt lgkmcnt(0)`. The producer is the load and
the consumer is the instruction that reads its destination. Both offsets
are relative to `.text` in the selected device image. A wait that drains
the relevant counter between those accesses would satisfy the dependency.

```bash
rj_waitcheck --list-kernels hazard.o
rj_waitcheck --diagnostics-jsonl hazards.jsonl --no-fail hazard.o
```

Each warning includes `repro_command` and `repro_argv` for the same
input, target, image index, entry and wave size. After changing the wait
in the kernel or compiler, rebuild and repeat the check. Offsets may
change after recompilation.

## Sweep a directory

```bash
rj_waitcheck --exhaustive --target gfx950 --summary-only -j 4 \
  --diagnostics-jsonl hazards.jsonl --no-fail /path/to/kernels
```

Unpack archives first. Check that the completed and discovered counts
match for both `code-objects` and `kernels`. Exit code `2` means the
sweep could not establish full coverage, even with `--no-fail`.

See the [waitcheck reference](../reference/waitcheck.md) for supported
targets, limitations and the C API.
