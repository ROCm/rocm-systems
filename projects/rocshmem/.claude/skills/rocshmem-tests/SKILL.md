---
name: rocshmem-tests
description: Build rocSHMEM and run functional, unit, ctest-tier, and heatmap/perf-comparison tests.
disable-model-invocation: true
---

# rocSHMEM build & test

Run from the project root. Build configs, build env knobs and runtime env vars are in AGENTS.md.

## Troubleshooting: UCX transport errors on IPC runs

Not needed by default; the drivers and CI do not set it. Only if a single-node IPC run fails or hangs in MPI/UCX setup (e.g. UCX probing a NIC it cannot use), restrict UCX to local transports for that run:

```bash
export UCX_TLS=sm,self,rocm,tcp
```

Don't set it for multi-node or network-backend (RO/GDA) runs.

## `ROCSHMEM_TEST_UUID`: MPI init vs uniqueid init

A **test-harness** variable (read only by `tests/functional_tests/test_driver.cpp`, not by the library). It picks how the functional tester initializes rocSHMEM when launched under `mpirun`:

- unset/`0`: plain `rocshmem_init()` (MPI-based).
- `1`: PMIx bootstrap, then `rocshmem_get_uniqueid` + `rocshmem_init_attr(ROCSHMEM_INIT_WITH_UNIQUEID)` (TCP bootstrap, no MPI init by the tester). Only effective if the tester was built with PMIx (`HAVE_PMIX`); otherwise it is ignored.

Set `ROCSHMEM_TEST_UUID=1` when:
- running the `host_*` tests (non-MPI IPC host path), and `buffer_register_symmetric`. `driver.sh` sets it automatically for these.
- using `ROCSHMEM_HEAP_ALLOCATOR_TYPE=vmm_posix`, which is incompatible with MPI-based init.

Notes:
- Not needed with `ROCSHMEM_TEST_SLR=1`: SLR always uses uniqueid init.
- `driver.sh` forwards it to `mpirun` (`-x`) when it is exported.
- ctest registers a `_uuid` variant of every test (e.g. `put_n2_w8_z1_1048576B_uuid`) with `ROCSHMEM_TEST_UUID=1`, next to the plain MPI-init test. Select with `ctest -R _uuid$` or exclude with `-E '_uuid$'`.
- The Docker image sets `ROCSHMEM_TEST_UUID=1` by default.

## Heap allocators (`ROCSHMEM_HEAP_ALLOCATOR_TYPE`)

- Default is `finegrained` (`src/memory/default_allocator.hpp`, `src/envvar.cpp`); `docs/env_variables.rst` wrongly says `uncached` on most archs.
- `vmm_posix`: needs ROCm 7.2+, Linux 5.6+, TCP bootstrap; incompatible with MPI-based init, so set `ROCSHMEM_TEST_UUID=1`.
- `vmm_fabric`: needs ROCm 7.14+ and gfx1250 (MI455). An error message in `src/rocshmem.cpp` mentions a `USE_HEAP_DEVICE_VMM_FABRIC` CMake flag; it no longer exists, the allocator is chosen only at runtime.

## Functional tests: `scripts/functional_tests/driver.sh`

```bash
T=./build/tests/functional_tests/rocshmem_functional_tests
./scripts/functional_tests/driver.sh $T <suite|test|"config"> <log_dir> [hostfile] [--artifact-dir=DIR]
./scripts/functional_tests/driver.sh $T all build/logs-all
./scripts/functional_tests/driver.sh $T "putnbi 2 8 1024 65536" build/logs-one
```

Keep log and artifact dirs under `build/` (gitignored).

- **Suites** (the `case` near the end of `driver.sh` is authoritative): `all`, `gda*`, `ro`, `heatmap`, `heatmaprma`, `heatmapcoll`, and any name *ending* in `rma put get amo sigops coll stream other tiles host`.
- **Single test**: a key of `TEST_NUMBERS` (e.g. `putnbi`, `amo_fadd`), alone (defaults: 2 ranks, 1 WG, 1 thread, 8 B) or as a quoted `"<name> <ranks> <workgroups> <threads> [max_msg_size]"`.
- **Suffix trap**: a bare name ending in a suite suffix runs that whole suite, e.g. `put`, `get`, `wgput`, `waveget`, `teamctxput`. Use the quoted config form for one of those (`"wgput 2 1 1024 65536"`).
- Failed tests are retried once if there are <= `RETRY_THRESHOLD` (5) of them.
- Env: `ROCSHMEM_TEST_SLR=1` (single-node launcher instead of `mpirun`; no hostfile), `ROCSHMEM_HEAP_SIZE`, `ROCSHMEM_BACKEND`, `NOVERIF`, `NOTIMEOUT`, `LOCALBUFTYPE`.

Direct run: `mpirun -n 2 $T -a <id|name> -w <wgs> -z <wg_size> [-s max_bytes] [-noverif] [-localbuftype heap|host|device|fine|uncached|managed]`. Prefer the numeric ID from `TEST_NUMBERS`: the names `-a` accepts are the lowercased X-macro names in `tests/functional_tests/tester.hpp` and can differ from the driver keys (e.g. `teamfcollect` vs `fcollect`). All flags: `tests/functional_tests/tester_arguments.cpp`.

## Heatmap (perf)

Slow, no timeout, no verification, says nothing about correctness. Only run when asked. The RMA heatmap raises `ROCSHMEM_HEAP_SIZE` to >= 22 GiB itself.

```bash
./scripts/functional_tests/driver.sh $T heatmap build/logs-heatmap --artifact-dir=build/artifacts-heatmap
./scripts/functional_tests/run_perf_compare.sh --suite heatmap --build-config ipc_single --pr <PR_NUM> --outdir build/perf-out   # baseline vs branch
```

`run_perf_compare.sh` flags: `--help` or `scripts/functional_tests/README-perf_compare.md`.

## Unit tests (GTest)

```bash
./scripts/unit_tests/driver.sh ./build/tests/unit_tests/rocshmem_unit_tests all
./scripts/unit_tests/driver.sh ./build/tests/unit_tests/rocshmem_unit_tests custom <ranks (>1)> "<gtest_filter>"
```

`all` runs a 4-rank pass only if >= 4 GPUs (override with `NUM_GPUS`), plus a 2-rank TDM pass if >= 2. With fewer GPUs it silently skips passes. The driver skips everything on gfx1201.

## ctest tiers

Select tiers by the tier labels. A tier label includes every tier before it. Definitions: `tests/test_categories.yaml`, labels applied by `tests/ApplyInstallTierLabels.cmake`.

| Label | Runs |
|---|---|
| `quick` | Pre-commit smoke (~1-2 min) |
| `standard` | quick + standard: PR gate |
| `comprehensive` | quick + standard + comprehensive |
| `full` | Everything, incl. flood/fence/heatmap |

`ctest -L` takes a regex and matches substrings, so anchor it: `-L '^standard$'`.

Don't select tiers with the extra labels `smoke`, `pre-commit`, `pr`, `nightly` or `weekly`. Each is attached to only one category's own tests, not to the tier. Unanchored, `-L pr` also matches `pre-commit` and `comprehensive` (so it runs quick + standard + comprehensive), and `-L weekly` runs only the full-only tests.

```bash
cd build && ctest -L '^quick$'     # or '^standard$', '^comprehensive$', '^full$'
ctest -R putnbi                    # by name
```

Pin a backend in a multi-backend build with `ROCSHMEM_BACKEND=<ipc|ro|gda> ctest -L ...`. The library reads `ROCSHMEM_BACKEND`, and `test_wrapper.sh` uses it for backend-specific skips. `ROCSHMEM_BACKEND_TYPE` only drives those skips, so it does not pin the backend.

"Run all tests" = `ipc_single` build, `ctest -L '^standard$'`, unit tests `all`. Heatmap only if asked.
