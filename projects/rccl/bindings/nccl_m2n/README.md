# nccl.m2n on ROCm

`nccl.m2n` (DTensor-style reshard between disjoint rank groups) from upstream
[NVIDIA/nccl-extensions](https://github.com/NVIDIA/nccl-extensions) `python/`, `nccl_m2n` part only, at
the commit in `UPSTREAM_VERSION`. It builds on the RCCL port of nccl4py (`../nccl4py`, whose
`nccl.bindings.cynccl` the Cython bindings use) and loads the `libnccl_m2n.so` that
`projects/rccl/contrib/nccl_m2n/Makefile.rocm` builds. `scripts/build.sh` stages it as
`nccl/m2n/lib/rocm/libnccl_m2n.so` in the wheel (`NCCL_EXTENSIONS_REQUIRE_NATIVE_LIBS=1` fails the build
without it); `NCCL_M2N_LIBRARY` overrides it. ROCm mode is chosen by the installed nccl4py (the RCCL
port), not by probing the GPU runtime.

For a release build of this wheel and the nccl4py port it pins, run
`contrib/nccl_m2n/scripts/manylinux_wheel.sh`, or take the pair from a run of the
`RCCL M2N wheels` workflow (`.github/workflows/rccl-m2n-wheels.yml`), which builds exactly that
and uploads them. Neither publishes to a package index; see the workflow's header for why.

## Installation

> **PyPI carries NVIDIA's `nccl-extensions` and `nccl4py` under these same names, at higher
> versions** (0.3.0 and 0.7.0 against this port's 0.1.0 and 0.2.0), so `pip install
> nccl-extensions` installs the CUDA packages. A plain `==0.1.0` or a range is no protection
> either: upstream has a 0.1.0 of its own, so the requirement matches both sides and quietly
> resolves to NVIDIA's whenever this port has no wheel for that interpreter, or its index is not
> in the set. Only the exact local version can never be satisfied from PyPI:
>
> No index serves these two wheels yet, so take them from a run of the `RCCL M2N wheels` workflow
> (`gh run download <run id> --repo ROCm/rocm-systems`, or the run's Artifacts panel) and point pip
> at that directory. The ROCm index stays, for the SDK the wheels pin:
>
> ```bash
> pip install --find-links ./rccl-m2n-wheels-rocm-<SDK version> \
>   --extra-index-url https://nightly.repo.amd.com/rocm/core/whl-next/ \
>   --pre "nccl-extensions[device-gfx942]==0.1.0+rocm<SDK version>"
> ```
>
> `<SDK version>` is the ROCm build the wheels were made against, as in
> `0.1.0+rocm10.3.0a20261203`, and it is also in the artifact's name. Nothing else has to be named:
> this wheel pins `nccl4py==0.2.0+rocm<SDK version>` and `rocm[libraries]==<SDK version>`, so pip
> takes the matching port from the same directory and the matching ROCm from the index. Neither
> source works alone: the artifact directory has no `packaging` or `numpy`, and the index has
> neither of these wheels.
>
> The `device-<target>` extra is not optional in practice. `rocm[libraries]` is host code only,
> and the GPU code objects live in `rocm-sdk-device-<target>`; without one the first RCCL kernel
> fails with `HIP failure: 'invalid device function'`. Pick the one for the GPUs in the machine —
> `device-gfx90a`, `device-gfx942` or `device-gfx950`, the architectures `libnccl_m2n.so` is built
> for. The extra forwards to `rocm[device-<target>]==<SDK version>` and to nccl4py's extra of the
> same name, the way RFC0019 has a binding pass device selection through to the SDK.
>
> Should either CUDA package land beside this port anyway, the import refuses with the installed
> and the expected version and the command that puts the pair back; `check_companion` in
> `nccl/_extensions/_rocm_check.py` and in nccl4py's `nccl/_rocm_companion.py` does that, from
> whichever half still has our code. Left to itself the mix fails much later and names neither
> package, with `No module named 'cuda.pathfinder'` or `cannot import name 'bindings' from 'cuda'`.

## How the right RCCL gets loaded

SDK wheel libraries are not on the loader's search path, so the build generates
`nccl/_extensions/_rocm_init.py`, which calls `rocm_sdk.initialize_process()` before the Cython
extensions import. That preloads `libamdhip64` and `librccl` from the ROCm SDK wheels this wheel
was built against, with `RTLD_GLOBAL`, and passes the recorded SDK build to `check_version` with
`fail_on_version_mismatch`, so an installation that drifted from the validated one fails at import
rather than at the first collective.

This matters because torch from TheRock ships its own `librccl.so.1`, and loading `nccl.m2n` beside
it would otherwise map two RCCLs or bind `libnccl_m2n` to the older one. Preloading through
`rocm_sdk` settles it for an SDK-built wheel, because the SDK's RCCL is the same file torch loads.

A wheel built against a *source* RCCL still needs the test-only `rocm/sitecustomize.py`, which
writes the private `rocm_sdk._ALL_CDLLS`. `LD_PRELOAD` alone does not do it there: torch preloads
its copy by absolute path, which glibc maps as a second `librccl`, and the load check then refuses
both. That hook is on `PYTHONPATH` for the `contrib/nccl_m2n/scripts` test lane only and ships in
neither wheel, which `ci/scripts/check_m2n_wheels.py` asserts.

A build with no `ROCM_SDK_VERSION` is a developer build against a system ROCm: it declares no SDK
dependency, generates an inert `_rocm_init`, and leaves loading to the system loader path.

On load, `nccl.m2n` checks the library (`nccl/_extensions/_rocm_check.py`): every visible GPU has an arch
listed in `gpu_archs.txt` next to `libnccl_m2n.so` (skipped if the file is absent, e.g. for an external
`NCCL_M2N_LIBRARY`), `ncclGetVersion()` is at least 2.30.5 (the `nccl_m2n.h` minimum), the five symbols
above resolve, and `/proc/self/maps` has a single `librccl`. Otherwise it raises with the details.

There is no version pin in `pyproject.toml`: RCCL is not a pip package of its own. TheRock ships it inside
`rocm-sdk-libraries`, versioned by ROCm (`10.3.0a…`), not by RCCL. A published build with the APIs now
exists: the ROCm nightlies carry RCCL 2.32.7, and `10.3.0a20261203` exports all five. The GA releases do
not yet, so a pin today would have to name a nightly. Adding `rocm-sdk-libraries>=<that build>` as a
dependency (or a `therock` extra) is the eventual fix; until then the load-time check is the guard.

## Upstream files and resync

29 files are upstream `python/` as is or with the edits in `rocm-port.patch`; the rest is ours (below). The
patch holds every change to upstream files (7 files): `setup.py`/`pyproject.toml`/`MANIFEST.in` (ROCm build,
no `nccl.ep`, staged `lib/rocm`, cibuildwheel/auditwheel, the SDK version and the `device-<target>` extras),
`nccl/_extensions/__init__.py` (runs the generated `_rocm_init`), `_runtime.py` (`is_rocm()`, lazy `cuda.*`),
and the two cybind-generated files `cynccl_m2n.pxd` (opaque stream typedef) and `_internal/nccl_m2n_linux.pyx`
(no `cuda.pathfinder` on ROCm, load-time check). A resync overwrites generated files, so never edit
upstream files without refreshing the patch.

The C library in `projects/rccl/contrib/nccl_m2n` comes from the same upstream commit
(`contrib/nccl_m2n/UPSTREAM_VERSION`); resync both together, the bindings follow `nccl_m2n.h`:

```bash
git -C <nccl-extensions> checkout <new commit>
./resync.sh <nccl-extensions>           # copy the upstream subset over this tree, then patch -p1 rocm-port.patch
# on rejects: fix the files by hand (*.rej), then
./resync.sh --refresh <nccl-extensions> # rewrite rocm-port.patch from the tree
# update commit/date in UPSTREAM_VERSION
```

After editing any upstream file here, run `resync.sh --refresh` against a checkout at the `UPSTREAM_VERSION`
commit and commit the patch with the change.

Ours (not in upstream): `README.md`, `UPSTREAM_VERSION`, `resync.sh`, `rocm-port.patch`,
`cmake/resolve_rccl/` (finds an installed RCCL with `find_package`),
`nccl/_extensions/_rocm_check.py` (load-time checks, including the refusal of NVIDIA's
same-named nccl4py), `nccl/_extensions/_rocm_init.py` (generated by
`setup.py`; preloads the SDK and checks its build) and
`tests/rocm/xdtensor_reshard_check.py` (DTensor reshard against a torch reference, communicator from
`nccl.core.Communicator` or `ProcessGroupNCCL._comm_ptr()`).

Intentionally not part of this port: `nccl.ep`, `nccl/m2n/examples/` (incl. the JAX example referenced by
`nccl/m2n/README.md`), `build_assets/`, the CUDA-only `ci/verify_m2n_package.sh`, and the `nccl.ep` tests.

Build and checks: `projects/rccl/contrib/nccl_m2n/scripts/README.md`.
