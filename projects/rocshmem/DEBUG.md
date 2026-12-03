Hacking and Debugging RocSHMEM
==============================

This documentation is mostly for core RocSHMEM developers and contributors. Power users may still find it useful.

How to debug parallel programs
------------------------------

When using Open MPI as the launch  mechanism, you can use `OMPI_MCA_mpi_abort_delay=-1` to keep parallel processes active after a crash. You can then use `ssh -t $nodename rocgdb -p $pid` to connect a `rocgdb` to the failed process. Sometimes errors are caught by UCX, `UCX_HANDLE_ERRORS=freeze` will have the same effect in such cases.

Look into `scripts/functional_tests/GDB_README` about an alternative technique that deploys multiple `xterm` to gdb into parallel processes.

GPU debug info level
--------------------

rocSHMEM is built with `-fgpu-rdc`, so every executable links the device code of the whole library once per GPU target. Full device debug info (variable locations and types) roughly triples that device code and can push executables past the 2 GiB that x86-64 relocations can address (`relocation R_X86_64_PC32 out of range` at link time). This affects sanitizer builds with debug info for many GPU targets, such as TheRock's asan-debug, host-asan-debug and tsan presets.

The `ROCSHMEM_DEVICE_DEBUG_INFO` option controls the *device* (GPU) debug info level whenever debug info is enabled; host debug info is never changed:

| Value | Device debug info |
|---|---|
| `AUTO` (default) | `LINES` for sanitizer builds (ASAN or TSAN, any build type), `FULL` otherwise |
| `FULL` | Whatever the build flags request (e.g. full `-g`) |
| `LINES` | Line tables only (`-gline-tables-only`): file:line, function names and inlined frames |
| `NONE` | No device debug info (`-g0`) |

A build counts as a sanitizer build when `ASAN=ON`, or when `CMAKE_CXX_FLAGS`/`CMAKE_CXX_FLAGS_<BUILD_TYPE>` contain a `-fsanitize=` flag naming `address` or `thread`. This is how super-projects such as TheRock enable sanitizers (`-fsanitize=address`, `-Xarch_host -fsanitize=address`, `-fsanitize=thread`) while leaving rocSHMEM's `ASAN` option `OFF`.

Debug info counts as enabled when those flags contain a debug flag (for example `RelWithDebInfo`, or `-g1` injected by a super-project) or when `ASAN=ON`. A build without debug info is not changed.

Line tables are enough for device stack traces (including device ASAN reports), profiler source mapping, and `rocgdb` breakpoints, stepping and backtraces. To inspect device local variables and structures in `rocgdb` in a sanitizer build, pass `-DROCSHMEM_DEVICE_DEBUG_INFO=FULL`; builds without a sanitizer keep full device debug info by default.

How to use the address sanitizer (ASAN)
---------------------------------------

Refer to [General documentation for ASAN on AMD GPUs][1].

### Compiling with ASAN

Add `-DASAN=ON` to the `cmake` invocation, whether configuring a fresh build directory or reconfiguring an existing one.
  `cmake . <...> -DASAN=ON`

Device ASAN needs xnack, and the compiler skips instrumenting device code for a target without it rather than failing. So with `ASAN=ON`, rocSHMEM builds gfx9 targets as `:xnack+` (keeping other features such as `:sramecc+`), builds gfx1250 as is since xnack is always on there, and drops every other target. It re-derives HIP's offload targets from the result on every configure. Simply toggling `-DASAN=ON`/`-DASAN=OFF` on an existing build directory is enough; no manual CMake cache surgery is required.

### Running with ASAN

You need to set environment variable `HSA_XNACK=1`. Do not forget to unset this variable when not using ASAN (it will impact performance).

You may need to add the path to `libclang_rt.asan-x86_64.so` into `LD_LIBRARY_PATH` by hand. Depending on the ROCm version, it may be in an unusual place, e.g., `$ROCM_ROOT/lib/llvm/lib/clang/19/lib/linux/libclang_rt.asan-x86_64.so`; `find /opt/rocm -name libclang_rt.asan-x86_64.so` may be required to find it.

ASAN may [crash when using Open MPI][2]. If that happens, set environment variable `OMPI_MCA_memory=^patcher`. Do not forget to unset this variable when not using ASAN (it will impact performance).

When running the program, the behavior of ASAN can be controlled with the `ASAN_OPTIONS` environment variable.

you can redude the amount of spurious leak reports by setting environment variable `LSAN_OPTIONS=suppressions=$ROCSHEM_SRC/scripts/lsan-suppressions.txt`.

### References

[1]: https://rocm.docs.amd.com/projects/llvm-project/en/docs-6.4.0/conceptual/using-gpu-sanitizer.html
[2]: https://github.com/open-mpi/ompi/issues/13069
