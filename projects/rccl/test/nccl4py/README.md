# RCCL nccl4py Build-Smoke Tests

## Description

This directory contains a pytest harness that validates the **uv / CMake
build path** for nccl4py -- the same path NCCL 2.29.7 shipped as
*"Added CMake for NCCL4Py build"*:

```bash
cmake -DBUILD_NCCL4PY=ON <rccl-build-dir>
cmake --build <rccl-build-dir> --target nccl4py   # -> uv build -> wheel
```

The harness mirrors `test/ir-device`: it drives the CMake target on demand
from a session-scoped fixture and **skips with a clear reason** (rather than
failing) when prerequisites are missing.

What it does, per session:

1. `cmake -DBUILD_NCCL4PY=ON <RCCL_BUILD>` -- (re)configure the existing RCCL
   build tree so the `nccl4py` target is reachable (exercises the
   root-`CMakeLists.txt` `BUILD_NCCL4PY` wiring added for RCCL).
2. `cmake --build <RCCL_BUILD> --target nccl4py` -- build the wheel via
   `uv build` into `<RCCL_BUILD>/dist`.
3. `uv venv` + `uv pip install <wheel> pytest` -- stand up an isolated
   Python 3.13 environment matching the wheel ABI; then `pip install`
   `$NCCL4PY_EXTRA_PACKAGES` into it, if set.
4. Run the CPU/GPU smoke modules in `bindings/nccl4py/tests/` with that
   environment's interpreter.

It exercises:

| Module | What it checks |
|--------|----------------|
| (wheel artifact) | `cmake --build --target nccl4py` produced a `.whl` |
| `test_rocm_extensions.py` | RCCL-only wrappers (`all_reduce_with_bias`, `all_to_all_v`) fail controlled |
| `test_version_and_codegen.py` | `nccl.__version__` is the installed distribution's version (`0+unknown` without one), and the generated `next` fields of `DevResourceRequirements`, `TeamRequirements` and `ConfigExt` link struct objects |
| `test_comm_properties_facade.py` | NCCL 2.31 communicator properties, config fields and GIN enum values reach the low-level structs (stand-in library) |
| `test_nvls_host_mode_config.py` | `NCCLConfig.nvls_host_mode` and `NcclNvlsHostMode` reach the low-level `ncclConfig_t` struct unchanged (no library call) |
| `test_gin_custom_peers.py` | Source-level GIN peer storage, pointer/count mapping and connection selection with real NumPy arrays, including sliced and unaligned inputs; the resource allocator is faked, with no native GIN or installed-wheel validation |
| `test_version_check.py` | Source-level version guards reject older libraries, including patch versions, and accept matching or newer libraries (fake bindings) |
| `test_struct_buffer_semantics.py` | Generated struct wrappers: `from_buffer` read-only flag, buffer-protocol `obj[0] = buf`, 2.32.4 GIN enums/fields |
| `test_encryption.py` | `nccl.core.set_encryption()` reaches `ncclSetEncryption` (no GPU) |
| `test_shim_surface.py` | HIP `cuda.core` shim (optional; self-skips without visible GPUs) |
| `test_window_flags.py` | Python GIN_ONLY flag reaches RCCL window registration (1 GPU; isolated subprocesses) |
| `test_coll_config.py` | All eight collectives select their config binding and pass algorithm settings and the launch completion event to RCCL; RCCL records the event on the collective's stream (1 GPU) |
| `test_group_window.py` | `register_window()` inside `nccl.core.group()` returns a handle (2 GPUs; self-skips on fewer) |
| `test_comm_config.py` | `NCCLConfig` RMA fields (`num_rma_ctx`, `num_rma_sig`) reach RCCL: a one-rank `Communicator.init` accepts a valid value and rejects -1 (1 GPU; self-skips without one) |
| `test_bindings_version.py` | Every versioned struct's `version` stamp is within the loaded RCCL's NCCL release (no GPU; also run by `-m nccl4py_cpu`), and `ncclCommQueryProperties` fills the 2.31 fields (query cases: 1 GPU; self-skip without one) |
| `test_flydsl_coop.py` | Cooperative groups of the device bitcode from a FlyDSL kernel: size, rank, thread count and sync (1 GPU, torch, flydsl and the bitcode; see below) |
| `test_flydsl_ir_fixes.py` | `ncclDevComm` accessors and the `_P`/`_X` shims of the device bitcode from a FlyDSL kernel, on a stand-in `ncclDevComm` (same needs) |
| `test_flydsl_peer_pointer.py` | `ncclGetPeerPointerTeam` of the device bitcode from a FlyDSL kernel (same needs) |

A GPU module that runs no test is reported as skipped, with its reasons.

The harness also runs an out-of-process `import nccl.bindings` check against
the uv env after the wheel is installed. The `test_loader_stubs.py` module
under `bindings/nccl4py/tests` is RCCL-version-specific (it expects certain
symbols to be absent) and is not part of this build-smoke suite.

## Standalone bindings check (no uv / CMake / pytest)

`run_bindings_semantics.sh [test-name-regex]` Cython-compiles only the
generated `nccl.bindings` modules into a scratch package and runs
`bindings/nccl4py/tests/test_struct_buffer_semantics.py` against it with plain
Python. It needs Python headers, a C++ compiler and Cython>=3.1/numpy/
setuptools (installed into a venv under `$RCCL_BUILD/nccl4py_standalone` when
missing). Exit codes: 0 pass, 1 failure, 2 build error, 77 skipped.

```bash
./run_bindings_semantics.sh test_baseline          # pre-2.32.4 wrapper behaviour
./run_bindings_semantics.sh 'test_(?!baseline)'    # 2.32.4 cybind semantics
```

## Prerequisites

Build RCCL once so `librccl.so` exists **and** `<RCCL_BUILD>` is a configured
CMake tree:

```bash
cmake -B build/release -DBUILD_TESTS=ON .
cmake --build build/release --target rccl
```

`uv` must be installed and on `PATH` (the `nccl4py` CMake target is
uv-driven): <https://docs.astral.sh/uv/getting-started/installation/>.

## Configuration (environment variables)

| Variable | Default | Description |
|----------|---------|-------------|
| `RCCL_DIR` | repo root (derived) | RCCL source root |
| `RCCL_BUILD` | `$RCCL_DIR/build/release` | RCCL CMake build dir (`librccl.so`, dist/) |
| `ROCM_PATH` | `/opt/rocm` | ROCm install root |
| `NCCL4PY_DIR` | `$RCCL_DIR/bindings/nccl4py` | nccl4py source tree |
| `NCCL4PY_VENV` | `<workdir>/nccl4py_uvenv` | uv venv the wheel is installed into |
| `NCCL4PY_EXTRA_PACKAGES` | (none) | More packages for that venv, space-separated |
| `RCCL_DEVICE_BC` | `$RCCL_BUILD/lib/librccl_device.bc` if built | Device bitcode for the FlyDSL GPU modules |
| `UV_PYTHON` | `3.13` | Python the uv venv/wheel target uses |
| `CMAKE` | `cmake` | cmake executable |
| `UV` | `uv` | uv executable |
| `NCCL_LIBRARY` | (auto) | Explicit path to `librccl.so` |

## Running

```bash
cd test/nccl4py
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Build nccl4py via uv/CMake + run smoke modules
pytest -v --cache-clear

# CPU-only smoke (no GPU required)
pytest -v -m nccl4py_cpu
```

The three `test_flydsl_*` GPU modules skip unless the venv has torch and
flydsl and the device bitcode is built. No CI configuration sets this up yet.
To run them, configure RCCL with `-DNCCL_EMIT_LLVM_IR=ON -DBITCODE_LIB_ARCH=<arch>`,
build the `llvm_ir` target, and name the packages, which pip installs:

```bash
export NCCL4PY_EXTRA_PACKAGES="torch flydsl numpy"
export PIP_EXTRA_INDEX_URL=<index with ROCm builds of torch>
pytest -v -m nccl4py_gpu -k flydsl
```

Build, env, and per-module logs are written to `logs/`.

## CI / test_runner integration

Register in a `test_runner` JSON config like `ir_device`:

```json
"nccl4py_build_smoke": {
  "extends": "default",
  "is_pytest": true,
  "setup_venv": true,
  "test_dir": "test/nccl4py",
  "num_ranks": 1,
  "num_nodes": 1,
  "num_gpus": 0,
  "timeout": 600,
  "tests": [
    {
      "name": "NCCL4Py_BuildSmoke_All",
      "description": "uv/CMake nccl4py wheel build + CPU smoke pytest modules",
      "test_filter": "ALL"
    }
  ]
}
```

On runners without a prior RCCL build (or without `uv`), every case
auto-skips.
