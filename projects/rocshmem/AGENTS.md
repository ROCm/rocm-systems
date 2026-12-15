# rocSHMEM

GPU-centric networking library for AMD ROCm with an OpenSHMEM-like API. It allocates a single symmetric heap in GPU memory, and GPU kernels issue put/get/AMO/collectives directly. Remote (target) addresses must be symmetric-heap addresses; non-symmetric local buffers can be registered with `rocshmem_buffer_register`.

- Project root: `projects/rocshmem` inside the `rocm-systems` monorepo.
- Code and `docs/` are the source of truth (`docs/build.rst`, `docs/env_variables.rst`, `docs/api/*.rst`). If this file disagrees with them, they win. A few docs are known to be stale; see "Known doc/code mismatches".
- Version: `VERSION_STRING` in `CMakeLists.txt`. Release notes: `CHANGELOG.md`.

## Repository map

| Path | Contents |
|---|---|
| `include/rocshmem/` | Public headers (`rocshmem.hpp`, `rocshmem_RMA/AMO/COLL/P2P_SYNC/SIG_OP/TILE.hpp`, `rocshmem_common.hpp`, ...) |
| `src/rocshmem.cpp` | Host init/finalize and runtime backend selection |
| `src/rocshmem_gpu.cpp` | Public API implementations; extract the backend/context from the opaque handle and delegate (device side avoids polymorphism, so delegation is explicit) |
| `src/backend_bc.{hpp,cpp}` | `Backend` base class (host-side library resources) |
| `src/ipc/`, `src/gda/`, `src/reverse_offload/` | Backends: IPC, GDA (`mlx5/ bnxt/ ionic/`), RO |
| `src/sdma/`, `src/lds_stage*.hpp` | SDMA transport; LDS-staged IPC copy (gfx1250, `USE_LDS_STAGE`/`USE_TDM`) |
| `src/memory/` | Symmetric heap and allocators (finegrained, coarsegrained, uncached, VMM posix/fabric), dlmalloc |
| `src/bootstrap/`, `src/sync/`, `src/containers/`, `src/net/` | Init/PE setup (socket bootstrap); ABQL mutex; containers; host verbs layer (`USE_HOST_VERBS`) |
| `src/assembly.hpp`, `src/atomic.hpp` | Inline-asm memory ops with per-arch `#if __gfx*__` branches; atomic helpers |
| `tests/functional_tests/`, `tests/unit_tests/` | MPI functional tester; GTest unit tests |
| `scripts/build_configs/` | One build script per backend combination |
| `scripts/functional_tests/`, `scripts/unit_tests/` | `driver.sh` test drivers (+ perf-compare tools) |
| `scripts/analysis/`, `scripts/debug/` | Commit-vs-commit codegen comparison; deadlock debugging (see `docs/analysis_tools.rst`) |
| `cmake/DeviceBitcode.cmake` | Builds `librocshmem_device_<arch>.bc` (used with `rocshmem_hipmodule_init`) |
| `docker/` | Dev container; `docker/README.md` is the reference |

## Backends

| Backend | CMake | Default | Notes |
|---|---|---|---|
| IPC | `USE_IPC` | **ON** | GPUs on the same host via ROCm inter-process mechanisms; no inter-node |
| RO (reverse offload) | `USE_RO` | OFF | Host proxy forwards ops, built on an MPI-RMA layer; inter-node; needs ROCm-aware Open MPI + UCX |
| GDA | `USE_GDA` + at least one of `GDA_MLX5`/`GDA_BNXT`/`GDA_IONIC` | OFF | GPU drives the NIC directly; inter-node. With no provider flag, GDA is disabled with a warning. With 2+ providers `GDA_MUX` is required (defaults ON). Needs libnuma |
| SDMA | `USE_SDMA` | follows `USE_IPC` | MI300X+; also needs libnuma; enabled at runtime with `ROCSHMEM_SDMA_ENABLED=1` |

Runtime selection (`src/rocshmem.cpp`):
- If the build has **all of IPC, RO and GDA**, `ROCSHMEM_BACKEND=ipc|ro|gda` picks one. Unset, it auto-selects: IPC if every PE is in one IPC group (normally one node), else GDA, else RO.
- Otherwise the compiled-in backend is used, with priority GDA > RO > IPC. In RO+IPC or GDA+IPC builds, IPC serves intra-node peers but atomics go through the network backend (`docs/build.rst`).

Other options: `USE_LDS_STAGE`, `USE_TDM` (gfx1250), `USE_THREADS`, `USE_WF_COAL`, `USE_SINGLE_NODE`, `USE_HDP_FLUSH`, `PROFILE`, `BUILD_{FUNCTIONAL,UNIT}_TESTS`, `BUILD_EXAMPLES`, `BUILD_CTESTS`, `BUILD_LOCAL_GPU_TARGET_ONLY`, `BUILD_DEBUG_TRACE_{HOST,DEVICE}`, `BUILD_DEBUG_DEVICE`. Defaults and the rest: `CMakeLists.txt`, `docs/build.rst`.

## Build

Compiler: `hipcc` (CMake sets `CMAKE_CXX_COMPILER` to the `hipcc` it finds if you don't), `-fgpu-rdc`.

GPU targets (`CMakeLists.txt`): the default list is `gfx90a gfx1100 gfx1201 gfx942`, plus `gfx950` when ROCm major > 6, plus `gfx1250` **and `gfx1250-strict`** when ROCm >= 7.14. Targets the compiler rejects are dropped. `-DGPU_TARGETS=...` overrides the list. `BUILD_LOCAL_GPU_TARGET_ONLY=ON` (CMake option or env var) builds only for GPUs found by `rocm_agent_enumerator`. `ASAN=ON` adjusts targets (`cmake/AsanGpuTargets.cmake`). Local arch: `rocminfo | grep -m1 'Name:.*gfx'`.

Local convention (not in the repo): `source ~/mpi_module.sh` (or `/app/mpi_module.sh`) before building or running MPI things, if the file exists.

```bash
mkdir -p build && cd build
../scripts/build_configs/ipc_single -DGPU_TARGETS=gfx950    # configure + build + install
cmake --build . --parallel 8 && cmake --install .           # incremental
```

Build scripts run from inside the build dir, forward extra args to cmake, and read `BUILD_TYPE`, `INSTALL_PREFIX`, `ASAN`, `BUILD_JOBS` (`_common.sh` + each script).

| Config | What it builds |
|---|---|
| `ipc_single` | IPC only, `USE_SINGLE_NODE=ON`; functional + unit tests, examples, ctests (default dev loop) |
| `all_backends` | IPC + RO + GDA (mlx5, bnxt, ionic); same tests |
| `gda_mlx5`, `gda_bnxt`, `gda_ionic` | GDA only (RO and IPC off) with that NIC. Plain `gda` sets no NIC flag, so pass `-DGDA_<NIC>=ON` or GDA gets disabled |
| `ro_net` | RO only; `ro_ipc`: RO + IPC; `ro_net_debug`: `ro_net` with `Debug` |
| `ipc_tests_only` | IPC, `BUILD_TESTS_ONLY=ON` (tests/examples only, for linking against an existing rocSHMEM; no unit tests) |
| `codecov` | Not a build config: a script that runs unit/functional tests with LLVM coverage over prebuilt `ipc/`, `ro_net/`, `ro_ipc/` build dirs |

## Run and test

Tests need a GPU. Prefer the drivers over hand-written `mpirun`. Suites, flags, ctest tiers and perf runs are in the **rocshmem-tests** skill.

```bash
./scripts/functional_tests/driver.sh ./build/tests/functional_tests/rocshmem_functional_tests putnbi build/logs-putnbi
./scripts/unit_tests/driver.sh ./build/tests/unit_tests/rocshmem_unit_tests all
cd build && ctest -L '^quick$'      # tiers: quick, standard, comprehensive, full (anchor the regex)
```

Test names/IDs come from the `TestType` enum in `tests/functional_tests/tester.hpp`; `driver.sh` mirrors them in `TEST_NUMBERS`. `scripts/unit_tests/driver.sh` skips unit tests on gfx1201.

Common runtime env vars (full list: `docs/env_variables.rst`):

| Variable | Purpose |
|---|---|
| `ROCSHMEM_BACKEND` | `ipc` / `ro` / `gda`; only meaningful in an all-backends build |
| `ROCSHMEM_HEAP_SIZE` | Symmetric heap bytes per PE (default 1 GiB) |
| `ROCSHMEM_HEAP_ALLOCATOR_TYPE` | `uncached`, `finegrained`, `coarsegrained`, `vmm_posix`, `vmm_fabric`. A runtime choice; there are no CMake heap flags |
| `ROCSHMEM_DISABLE_MIXED_IPC` | `1` = force the network backend even when IPC is available |
| `ROCSHMEM_MAX_NUM_CONTEXTS` | Max contexts (default 32) |
| `ROCSHMEM_DEBUG_LEVEL` | `NONE ERROR(default) WARN ENV VERSION INFO API TRACE`; `API`/`TRACE` need `BUILD_DEBUG_TRACE_*` |
| `ROCSHMEM_SDMA_ENABLED` | `1` = use the SDMA engine for transfers >= `ROCSHMEM_SDMA_THRESHOLD` (needs a `USE_SDMA` build) |

## API conventions

Public headers are in `include/rocshmem/`; exact names and types are in `docs/api/*.rst` and the headers, so look them up instead of guessing. Pages: `docs/api/{rma,amo,coll,pt2pt_sync,sigops,memory_ordering,memory_management,teams,ctx,init,tile,lds_stage}.rst`.

- Ops are named `rocshmem_<TYPE>_<op>` and `rocshmem_ctx_<TYPE>_<op>` (context variant). Device calls also come in `_wave` (wavefront) and `_wg` (workgroup) scopes. Some host APIs have `_on_stream` variants.
- Blocking ops return when complete locally. `_nbi` ops return once posted; use `rocshmem_quiet()` to complete them (`rocshmem_fence()` only orders, it does not wait).
- Device-side code is heavily templated and inlined; arch-specific behavior (wait counters, cache modifiers) is in `src/assembly.hpp`.

## Debugging

- Runtime: `ROCSHMEM_DEBUG_LEVEL`. Build time: `BUILD_DEBUG_TRACE_HOST/DEVICE`, `BUILD_DEBUG_DEVICE`.
- Logging macros live in `src/log.hpp`: host `LOG_ERROR/ERROR_EXIT/ERROR_ABORT/WARN/INFO/API/TRACE`; device `LOGD_ERROR/ERROR_ABORT/WARN/INFO/API/TRACE`. Using a `LOG_` macro in device code (or `LOGD_` in host code) is a compile error. The macros append the newline, so don't add `\n`. Format per `CONTRIBUTING.md`: `host::funcname (param=%p, pe=%d)` / `device::funcname (ctx=%zd, ...)`.
- Hangs, crashes, ASAN, rocgdb: `DEBUG.md`; deadlock analysis scripts in `scripts/debug/`.

## Known limitations

- IPC does not support inter-node communication.
- `vmm_posix` needs ROCm 7.2+, Linux 5.6+, TCP bootstrap, and is incompatible with MPI-based init (use uniqueid init). `vmm_fabric` needs ROCm 7.14+ and gfx1250 (MI455).

## Known doc/code mismatches (code wins)

- Default heap allocator: `src/memory/default_allocator.hpp` and `src/envvar.cpp` default to `finegrained`; `docs/env_variables.rst` says `uncached` on most archs.
- Default `ROCSHMEM_DEBUG_LEVEL` is `ERROR` in code and `docs/env_variables.rst`; `CONTRIBUTING.md` says `WARN`.
- `docs/build.rst` says any backend combination can be selected at runtime; the code only does so when IPC, RO and GDA are all built.
- `src/rocshmem.cpp` has an error message that mentions `USE_HEAP_DEVICE_VMM_FABRIC`; that CMake flag no longer exists.

## Contributing

- Commits need `Signed-off-by` (`git commit -s`).
- In this monorepo PRs target `develop`. `CONTRIBUTING.md` (written for the standalone ROCm/rocSHMEM repo) says both `develop` and `dev`.
- Style is `.clang-format` (clang-format >= 22, 100 columns). Format only the lines you change (`git clang-format --style file`); see the **rocshmem-format** skill.

## Skills

Skills are in `.claude/skills/` and have `disable-model-invocation: true`, so Claude does not pick them up on its own; the user runs them with `/<name>`. When a task clearly matches one, `Read` its `SKILL.md` first. Run the scripts; never `cat`/`Read` them or their outputs wholesale.

| Skill | When |
|---|---|
| `rocshmem-tests` | Build configs, functional/unit/ctest runs, heatmap and PR-vs-baseline perf runs |
| `rocshmem-occupancy-analysis` | VGPR/SGPR/scratch/LDS/occupancy before vs after a change (working tree or commit-vs-commit) |
| `rocshmem-asm-analysis` | Per-arch GCN assembly of one source file (`asm.py`); call and inlining checks on a real build (`inline.py`) |
| `rocshmem-att-profile-analysis` | ATT (`rocprofv3 --att`) instruction-level stall analysis of one slow kernel |
| `rocshmem-format` | Format/check C/C++/HIP code with clang-format (changed lines, or specific paths) |

Skill outputs go under `build/` (gitignored): `build/asm-runs/` (assembly, disassembly, inline census), `build/profiles/`, test logs `build/logs-*`. Resource-usage reports and build caches go to `projects/` (sibling of the project dir).
