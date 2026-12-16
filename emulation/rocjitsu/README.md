![rocjitsu](docs/assets/rocjitsu.svg)

# rocjitsu: ROCm&trade; Just-in-Time Suite

[![rocjitsu CI](https://github.com/ROCm/rocm-systems/actions/workflows/rocjitsu-ci.yml/badge.svg)](https://github.com/ROCm/rocm-systems/actions/workflows/rocjitsu-ci.yml)

An emulation toolkit for running AMD GPU applications on simulated or
real hardware. Supports three execution strategies:

- **Simulation** — Full ISA emulation on simulated GPU hardware via
  LD_PRELOAD interposition. No physical GPU or kernel module required.
- **Dynamic Binary Translation (DBT)** — Cross-ISA translation enabling
  applications compiled for one GPU architecture to run on another.
- **Dynamic Binary Instrumentation (DBI)** — Runtime instrumentation
  of GPU kernels for profiling, tracing, and analysis.

## Supported architectures

| Architecture | GFX Target | ISA Family | Simulation |
|---|---|---|---|
| CDNA1&trade; | gfx908 | gfx9.08 | Experimental |
| CDNA2&trade; | gfx90a | gfx9.0a | Experimental |
| CDNA3&trade; | gfx942 | gfx9.4 | Beta |
| CDNA4&trade; | gfx950 | gfx9.4 | Beta |
| CDNA5&trade; | gfx1250 | gfx12.5 | Beta |
| CDNA5&trade; | gfx1251 | gfx12.5 | Experimental |
| RDNA1&trade; | gfx1010 | gfx10.1 | Beta |
| RDNA2&trade; | gfx1030 | gfx10.3 | Beta |
| RDNA3&trade; | gfx110x | gfx11 | Beta |
| RDNA3.5&trade; | gfx1151 | gfx11 | Beta |
| RDNA4&trade; | gfx120x | gfx12 | Beta |
| RISC-V | RV64I | RV | Experimental |

AMDGPU ISA families follow [LLVM's major subarchitectures](https://llvm.org/docs/AMDGPUUsage.html#amdgpu-major-subarch-table).
LLVM lists no [generic processor](https://llvm.org/docs/AMDGPUUsage.html#amdgpu-generic-processor-table) for gfx908 or gfx90a.

CDNA4&trade; to CDNA3&trade; dynamic binary translation is experimental.

<!-- \NPI new GPU: add a row to the supported-architectures table above. -->

## Project layout

```
lib/
  simdojo/              Simulation engine (PDES framework)
  rocjitsu/
    include/rocjitsu/   Public C API
    src/rocjitsu/
      vm/amdgpu/        GPU hardware model (CP, CU, caches, memory)
      isa/arch/amdgpu/  Hand-written ISA support; generated/ holds generated ISA files
      kmd/linux/        KFD driver emulation + LD_PRELOAD interposer
      code/             Code object loader, basic block analysis
      code/dbt/         Dynamic binary translator
      code/patch/       Code object patcher, spill manager
      code/analysis/    Register liveness and def-use analysis
      config/           JSON/FlatBuffers configuration
  util/                 Shared utilities
  python/amdisa/        ISA codegen pipeline
python/                 Python callable execution and sessions
tools/rocjitsu/         CLI (local, daemon, attach modes)
configs/                GPU topology JSON files
schemas/                FlatBuffers schemas
tests/                  Test suite
docs/                   Design documents and guides
website/                Public web applications
  dashboard/            React dashboard source and web tests
  handbook/             Markdown documentation and blog site
```

When adding a guide under `docs/`, also register it in the handbook navigation.
See [Adding a guide](website/handbook/README.md#adding-a-guide) for the steps and
local validation command.

See [website/handbook/README.md](website/handbook/README.md) to build and preview the
Handbook. The simulation-performance dashboard has its own
[website/dashboard/README.md](website/dashboard/README.md).

## Building

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

See [docs/building.md](docs/building.md) for CMake options, sanitizers,
and formatting setup.

## Running tests

```bash
ctest --test-dir build
```

HIP kernel tests and RCCL daemon tests require an ROCm installation.
They are disabled automatically when `hipcc` or `libhsa-runtime64` is
not found.

Floating-point mode tests run in 16 batches to share process startup and
GoogleTest registration. Per-case fixtures and assertions are unchanged.
Run all batches with:

```bash
ctest --test-dir build -L '^fp-mode$' --output-on-failure
```

Each batch writes per-case GoogleTest results under `build/tests/gtest-results/`.
Installed tests use the same batches and write results under `gtest-results/`
in the installed test directory. The launcher removes each batch's previous XML
before starting GoogleTest to avoid stale results after a crash or timeout.
Cleanup errors fail the batch before GoogleTest starts.
If the launcher cannot start or finish cleanup, an older report may remain;
use CTest's status alongside the XML.
CTest batches ignore an inherited `GTEST_FILTER` and suppress passing-case output;
failure diagnostics and per-case XML are retained. To select individual cases or
a family, run the dedicated executable with a GoogleTest filter:

```bash
build/tests/rocjitsu_fp_mode_tests --gtest_filter='BinaryF32/ValuFpModeTest.*'
```

## Running HIP workloads

```bash
# Local mode (in-process simulation)
rocjitsu --config configs/gfx950_mi350x_kmd.json -- ./my_hip_app

# Daemon mode (separate daemon process)
rocjitsu --daemon --config configs/gfx950_mi350x_kmd.json -- ./my_hip_app
```

If you encounter numerical discrepancies, try `rocjitsu --bit-exact` (also
available with `mirage run`). This selects `bit_exact_best_effort`: bit-exact
arithmetic where supported by rj-arith, with approximate fallback elsewhere.
The expert JSON setting also offers strict guarantees for instructions handled
by rj-arith; see [CPU arithmetic policy](docs/configuration.md#cpu-arithmetic-policy)
for the modes and default. `RJ_LOG=info` reports the effective policy at VM initialization.

See [docs/rocjitsu-cli.md](docs/rocjitsu-cli.md) for all CLI modes.

## VGPR observation contract

Execution plugins observe architectural instruction-level VGPR reads and
writes. Callback lane and byte masks describe the architectural register
effect, including masked and sub-dword operations. Internal storage operations
used to preserve unaffected register state are not reported as additional
instruction effects.

Asynchronous memory operations use a separate lifecycle. The race detector
records register dependencies when the operation is issued. Later completion
updates register storage without reporting the same instruction effect again.
See
[docs/plugins.md](docs/plugins.md) for the plugin contract.

## Running PyTorch

```bash
rocjitsu --daemon --config configs/gfx950_mi350x_kmd.json -- \
  python3 -c "import torch; x = torch.randn(4, 4, device='cuda'); print(x @ x)"
```

See [docs/building.md](docs/building.md) for container setup with PyTorch.

The [Python API](python/README.md) provides `rocjitsu.run` and persistent `Session`
workers. Scripts, tests, interactive shells, and notebooks use the same library.

## Documentation

### Getting started

| Document | Description |
|---|---|
| [Building](docs/building.md) | Build options, sanitizers, container setup |
| [Benchmarking](docs/benchmarking.md) | Reproducible performance and memory measurement protocol |
| [Statistics](docs/statistics.md) | Counters, histograms, configuration, and SQLite/CSV export |
| [Configuration](docs/configuration.md) | JSON config format and topology |
| [Two-node RCCL NET smoke](docs/rccl-scaleout.md) | Reproduce an unqualified gfx1250 daemon-mode control |
| [QEMU VFIO-user compute](docs/qemu-vfio.md) | Run a gfx1250 guest and qualify a GEMM workload |
| [Python API](python/README.md) | Configuration presets, callable workers, and sessions |
| [CLI & Transport](docs/rocjitsu-cli.md) | CLI modes, daemon RPC protocol |
| [Race Detector](docs/race-detector.md) | Race detection tutorial and internals |
| [ConSan](docs/consan.md) | Native ISA instrumentation, capture, offline LDS analysis, and [validation suites](docs/consan-validation.md) |
| [Debugging with ROCgdb](docs/rocgdb-debugging.md) | Debug emulated GPU kernels with ROCgdb: breakpoints, watchpoints, faults, multi-wave |

### Design

| Document | Description |
|---|---|
| [Architecture](docs/architecture.md) | Component overview and layer map |
| [Plugins](docs/plugins.md) | Execution plugin system and sink API |
| [VM Design](docs/vm-design.md) | GPU hardware model (CP, CU, caches, KMD) |
| [Simdojo Engine](docs/simdojo.md) | PDES simulation framework |
| [DBT Design](docs/dbt-design.md) | Binary translator architecture |
| [DBI Design](docs/dbi-design.md) | Binary instrumentation (in progress) |
| [Fault Injection](docs/fault-injection.md) | Offline mutation architecture, features, target coverage, and limitations |
| [Codegen](docs/codegen.md) | ISA codegen pipeline and regen commands |
| [ISA Target Providers](docs/isa-target-providers.md) | Static target registration and per-component subsets |

### Reference

| Document | Description |
|---|---|
| [Utilities](lib/util/README.md) | Shared utility library (`lib/util/`) |
| [ISA Gap Audit](docs/isa-gap-audit.md) | Workflow for auditing manual, XML, and rocjitsu ISA semantic gaps |
| [rj_dbt_translate](docs/rj_dbt_translate.md) | Standalone DBT translation tool |
| [CHANGELOG](CHANGELOG.md) | Release history |

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before submitting changes. It
covers where new code should live, which existing libraries to use and
extend, the codegen workflow, and code style conventions.

## License

[MIT License](LICENSE.md) &mdash; Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
