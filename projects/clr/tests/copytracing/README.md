# HIP Copy-Tracing Tests

Tests for HIP copy tracing: the `__hipToolsCopy_fn` tools-table entry, the built-in
`hip::trace::CopyTraceTool`, and the CLR SDMA / copy-kernel hooks.

## Layout

```
projects/clr/tests/copytracing/
├── CMakeLists.txt                  # Standalone host-only build of the unit tests
├── unit/
│   ├── test_harness.hpp            # Zero-dependency C++17 runner and record builders
│   ├── hip_tools_copy_abi.h        # Every size/offset of hip_tools_copy.h, with LP64 values
│   ├── test_hip_tools_copy_c.c     # Strict C99 build of hip_tools_copy.h reporting its layout
│   ├── test_roccopytrace.cpp       # Real rocclr/device/rocm/roccopytrace.hpp bookkeeping
│   ├── test_copy_trace_abi.cpp     # Layout and values, null and short records
│   ├── test_copy_trace_submit.cpp  # SUBMIT gating, ids, fields, chaining, concurrency
│   ├── test_copy_trace_complete.cpp# Clock conversion, 0/0 handling, batch units, larger records
│   └── stubs/                      # tools table without hip_runtime.h; in-memory TraceLogging
└── external/
    ├── copy_tracing_workloads.cpp  # [GPU REQUIRED] Per-workload HIP copy driver
    ├── parse_and_verify_trace.py   # LTTng trace parser (bt2 / babeltrace2 / babeltrace)
    └── run_copy_tracing_tests.sh   # [GPU REQUIRED] Per-workload LTTng session test runner
```

## 1. Host-only unit tests (no GPU, no ROCm install, no LTTng)

Both executables link the **real** `hipamd/src/trace/hip_copy_trace.cpp` against the real
`hip_tools_copy.h`, `hip_trace.hpp` and `shared/rocm-trace/include/rocm/trace/{trace,values}.h`;
only `<tracelogging/TraceLoggingProvider.h>` and the non-copy parts of `hip_api_trace.hpp` are
stubbed. `test_copy_trace_tool` is built from every `unit/test_copy_trace_*.cpp`.

Covered:
- Public-header ABI: `sizeof`/`offsetof` of every field identical in C++17 and strict C99, pinned
  on LP64, and the enum values.
- Null record, short heap allocations (`malloc(8)`, `malloc(offsetof(tool_data))`,
  `malloc(sizeof - 1)`; under ASan any out-of-bounds access traps), and larger records whose
  trailing fields are preserved.
- SUBMIT gating, independent SDMA and BLIT controls, increasing nonzero `tool_data`, every field
  of `sdma_copy_submit` and `blit_copy_submit`, batch units (`N` submits, `1` complete), tool
  chaining, and unique ids from concurrent threads.
- `CLOCK_BOOTTIME -> CLOCK_MONOTONIC` conversion (fixed offset, real clock, `0/0` kept, offset above
  `start`/`end`, `clock_gettime` failure, `BOOTTIME < MONOTONIC` jitter).
- Tracker bookkeeping (`roccopytrace.hpp`): no double tag, `tool_data == 0` refused, rollback
  without `pending` underflow, reuse after `TakeCopyComplete`, `SetCopyTimes` validity, and a
  handshake with the real tool.

```sh
cmake -S projects/clr/tests/copytracing -B /tmp/copytracing-unit-build
cmake --build /tmp/copytracing-unit-build
ctest --test-dir /tmp/copytracing-unit-build --output-on-failure
```

With sanitizers, add for example
`-DCMAKE_C_FLAGS="-O1 -g -fsanitize=address,undefined" -DCMAKE_CXX_FLAGS="-O1 -g -fsanitize=address,undefined"`
(or `-fsanitize=thread`) and the same `-DCMAKE_EXE_LINKER_FLAGS`.

Host-only self-tests of the external tooling:

```sh
python3 projects/clr/tests/copytracing/external/parse_and_verify_trace.py --self-test
projects/clr/tests/copytracing/external/run_copy_tracing_tests.sh --work-dir /tmp/my-dir --self-test-workdir
```

The `VirtualGPU` tracker wiring around `roccopytrace.hpp` (`rocvirtual.{hpp,cpp}`) needs ROCr,
`amd::Device` and the rest of rocclr, so it is covered on hardware instead: owner-only external CPU
waits (`cross_stream_wait` under `ROC_CPU_WAIT_FOR_SIGNAL=1`, on both the retiring and legacy
trackers), graph capture dropping pending records, per-op batch units, staging kinds, rect row
fallback (`PARTIAL`), and signal/direction/bytes fidelity. Fault-only branches (a mid-batch HSA copy
failure, the `HIP_SKIP_ABORT_ON_GPU_ERROR` escape in `WaitForSignal`, `Reclaim` under signal
pressure, nested `submitKernelInternal` work) are not exercised without fault injection.

## 2. External GPU + LTTng tests (`[GPU REQUIRED]`)

Requires a Linux host with an AMD GPU (e.g. gfx1201), `libamdhip64` built with
`-DHIP_ENABLE_ROCM_TRACE=ON`, `hipcc`, `lttng-tools`, and babeltrace2 (Python `bt2` or the
`babeltrace2` / `babeltrace` CLI).

`ROCM_TRACE_KW_COPY_TIME` is `0x10ULL` (bit 4), so TraceLogging appends `;k4;` to the event names
on LTTng (e.g. `rocm_hip:sdma_copy_complete;k4;`); sessions match them with
`lttng enable-event --userspace 'rocm_hip:sdma_copy_complete*'`.

```sh
projects/clr/tests/copytracing/external/run_copy_tracing_tests.sh
```

Options:
- `--bin <path>`: a prebuilt `copy_tracing_workloads` instead of building with `hipcc`
- `--work-dir <parent-dir>`: where the runner creates its own `run-XXXXXX` directory (it never
  deletes `<parent-dir>`)
- `--staged-bytes <N>`: pageable size for the `staged` case (default `49152`, between the 16 KiB
  blit threshold and the 64 KiB pinning threshold)
- `--keep-traces`: keep the `run-XXXXXX` directory
