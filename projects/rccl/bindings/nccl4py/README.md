# nccl4py: Python Bindings for RCCL

Python bindings for the [ROCm Communication Collectives Library
(RCCL)](https://github.com/ROCm/rocm-systems/tree/develop/projects/rccl), AMD's drop-in replacement for
NVIDIA NCCL on ROCm. This package is a fork of the upstream NVIDIA
[nccl4py](https://github.com/NVIDIA/nccl/tree/master/bindings/python/nccl4py)
v0.2.0 and provides both low-level Cython bindings and a high-level
Pythonic API for RCCL collective operations.

## Highlights

- **Drop-in API:** keeps the upstream `nccl.bindings` /
  `nccl.core` import paths, so applications written against NCCL
  on CUDA work unchanged on RCCL on ROCm.
- **HIP-backed `cuda.core` shim:** ROCm hosts get
  `from cuda.core import ...` resolved via
  `nccl._hip_compat.cuda_core_shim` (backed by `hip-python`)
  without pulling NVIDIA `cuda-bindings` / `cuda-core`. The shim
  is registered in `sys.modules` on `import nccl`, so `from
  cuda.core import ...` resolves to the HIP backend after
  `import nccl` has run; it is **not** shipped as a top-level
  `cuda` package on disk to avoid shadowing co-installed
  distributions that contribute to the `cuda.*` namespace
  (`cuda-bindings` pulled transitively by PyTorch / RAPIDS /
  Triton / nsight tooling).
- **RCCL-only collectives:** wrappers for
  `ncclAllReduceWithBias` and `ncclAllToAllv` (which exist in
  `librccl.so` but have no upstream NCCL equivalent) are exposed
  via [`nccl.bindings.rocm_extensions`](nccl/bindings/rocm_extensions.pyx).
- **No CUDA toolchain at build time:** Cython extensions treat
  `cudaStream_t` as an opaque `void*`; `librccl.so` is resolved at
  runtime via `dlopen`. `pip install .` works on a ROCm host
  without `CUDA_HOME`.

## Requirements

- **Runtime:** `librccl.so` resolved at first use. Discovery order:
  1. `NCCL_LIBRARY=<path>` (explicit override; path or SONAME).
  2. `ctypes.util.find_library("rccl")` (the loader's `ldconfig`
     cache).
  3. `$ROCM_PATH/lib/librccl.so`, then `$HIP_PATH/lib/librccl.so`.
  4. Bare `librccl.so`, resolved via `LD_LIBRARY_PATH` / the standard
     loader search paths.
- **Python:** 3.10 or later.
- **Python deps:** `hip-python`, `numpy`, `packaging` (resolved
  automatically by `pip`).

## Installation

> **PyPI carries NVIDIA's `nccl4py` under this same name, at a higher
> version** (0.7.0 against this port's 0.2.0), so `pip install nccl4py`
> installs the CUDA package. A plain `==0.2.0` or a range is no
> protection either: upstream has a 0.2.0 of its own, so the requirement
> matches both sides and quietly resolves to NVIDIA's whenever this port
> has no wheel for that interpreter, or its index is not in the set.
> Only the exact local version can never be satisfied from PyPI:
>
> No index serves this wheel yet, so take it from a run of the
> `RCCL M2N wheels` workflow (`gh run download <run id> --repo
> ROCm/rocm-systems`, or the run's Artifacts panel) and point pip at
> that directory. The ROCm index stays, for the SDK the wheel pins:
>
> ```bash
> pip install --find-links ./rccl-m2n-wheels-rocm-<SDK version> \
>   --extra-index-url https://nightly.repo.amd.com/rocm/core/whl-next/ \
>   --pre "nccl4py[device-gfx942]==0.2.0+rocm<SDK version>"
> ```
>
> `<SDK version>` is the ROCm build the wheel was made against, as in
> `0.2.0+rocm10.3.0a20261203`, and it is also in the artifact's name.
> The wheel pins `rocm[libraries]` to that same build and refuses any
> other at import.
>
> The `device-<target>` extra is not optional in practice.
> `rocm[libraries]` is host code only, and the GPU code objects live in
> `rocm-sdk-device-<target>`; without one the first RCCL kernel fails with
> `HIP failure: 'invalid device function'`. Pick the one for the GPUs in
> the machine — `device-gfx90a`, `device-gfx942` or `device-gfx950` — and
> it forwards to `rocm[device-<target>]==<SDK version>`.
>
> Should NVIDIA's `nccl-extensions` land beside this port anyway, the
> import refuses with the installed and the expected version and the
> command that puts the pair back (`check_companion` in
> `nccl/_rocm_companion.py`). Left to itself the mix fails much later
> and names neither package.

`pip install .` is the supported install path from a source tree on ROCm:

```bash
pip install .
```

Verify the installation and inspect the loaded component versions:

```python
import nccl.core as nccl

nccl.show_versions()
```

`nccl.core` ships inline type information for
[PEP 561](https://peps.python.org/pep-0561/)-compatible type checkers.

See [`examples/01_basic`](examples/01_basic) for MPI-based collective and
point-to-point examples.

> **Note:** The `Makefile` and `CMakeLists.txt` shipped in this
> directory are inherited from upstream NVIDIA `nccl4py` and target
> NVIDIA hardware (they require `CUDA_HOME` / `nvcc` and pull
> CUDA-only `torch` / `cupy` wheels). They are out of scope for the
> ROCm bring-up and tracked separately under release engineering;
> use `pip install` on ROCm hosts.

For a development environment with the test extras:

```bash
pip install -e .
pip install pytest pytest-mpi pytest-cov mpi4py ml-dtypes
```

## Tests

The unit-style files (`tests/test_loader_stubs.py`,
`tests/test_shim_surface.py`, `tests/test_rocm_extensions.py`) run
under a single rank without any GPU and are useful as smoke tests:

```bash
pytest tests/test_loader_stubs.py tests/test_shim_surface.py tests/test_rocm_extensions.py
```

The collective-correctness and PyTorch / CuPy interop tests are
marked `@pytest.mark.mpi` and require `mpirun -np N` plus visible
GPUs:

```bash
mpirun -np 8 pytest -m mpi tests/
```

`tests/conftest.py` skips MPI-tests gracefully on hosts without
`mpi4py`, `torch`, or any visible GPU; the 8-rank tests `xfail`
when fewer than 8 GPUs are visible.

## Examples

[examples/01_basic/](examples/01_basic/) contains minimal,
self-contained scripts:

```bash
mpirun -np 4 python examples/01_basic/01_allreduce.py
mpirun -np 2 python examples/01_basic/02_send_recv.py
```

## Experimental Cython Support

The package includes `nccl/bindings/cynccl.pxd` as an experimental Cython API:

```cython
from nccl.bindings cimport cynccl
```

This allows Cython extensions to call NCCL functions with minimal Python
overhead.

## Layout

- [`nccl/bindings/`](nccl/bindings/) - Cython bindings to the
  RCCL/NCCL C ABI; vendored from upstream `nccl4py` with the
  patches needed to drop the CUDA driver-types include and to
  resolve `librccl.so` via `dlopen`.
- [`nccl/_hip_compat/`](nccl/_hip_compat/) - HIP/ROCm-only
  compatibility layer; not a public API. Hosts the
  `cuda_core_shim` package registered in `sys.modules` as
  `cuda.core` by `nccl/__init__.py`.
- [`nccl/core/`](nccl/core/) - the high-level Pythonic surface
  (Communicator, Buffer, Group, ...).

## References

- [RCCL](https://github.com/ROCm/rccl)
- [RCCL documentation](https://rocm.docs.amd.com/projects/rccl/en/latest/)
- [Upstream NVIDIA nccl4py](https://github.com/NVIDIA/nccl/tree/master/bindings/python/nccl4py)
