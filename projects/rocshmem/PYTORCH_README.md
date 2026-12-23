# Testing rocSHMEM with PyTorch + Triton

Validates that rocSHMEM (`develop`) device bitcode and host library work from Triton kernels in PyTorch.
Verified on 4x gfx1250, ROCm 10.3, PyTorch main `080fb45`, Triton 3.9.0+git0914dab3.

**Automated:** [run_pytorch_validation.sh](run_pytorch_validation.sh) performs all of steps 1-4 below
(and can compare two rocSHMEM commits); run it with `--help`. The sections below are the manual
equivalent, useful for understanding or debugging each step.

```bash
./run_pytorch_validation.sh                                      # test HEAD (committed code only)
./run_pytorch_validation.sh --commit1 <old> --commit2 <new>      # compare two commits
./run_pytorch_validation.sh --pytorch-patch pytorch-rocshmem-implicit-team.patch   # see "ROCm version vs. rocSHMEM ABI"
```

## ROCm version vs. rocSHMEM ABI (read this first)

rocSHMEM commit `fe767764a8` (AIROCSHMEM-574) removed the `team` argument from the non-ctx device
bitcode wrappers for reduce (`rocshmem_<T>_{sum,min,max,prod}_reduce_wg`), alltoall and broadcast.
`develop` is therefore the ROCm 10.4 ABI. PyTorch picks the call shape from `torch.version.rocm`
(`_ROCSHMEM_IMPLICIT_TEAM = _ROCM_VERSION >= (10, 4)` in
`torch/distributed/_symmetric_memory/_rocshmem_triton.py`), so a PyTorch built for ROCm 10.3
still passes the old `team` argument. Against `develop` bitcode the arguments shift, and the
`sum`/`min_max`/`prod` reduce tests abort with `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`
(`Exited with -6`; AIROCSHMEM-627). Nothing is wrong in rocSHMEM.

When testing a rocSHMEM commit that includes `fe767764a8` with a PyTorch that reports ROCm < 10.4,
apply [pytorch-rocshmem-implicit-team.patch](pytorch-rocshmem-implicit-team.patch) to the PyTorch
checkout. It lowers that version gate from 10.4 to 10.3.

```bash
./run_pytorch_validation.sh --pytorch-patch pytorch-rocshmem-implicit-team.patch   # applied, then reverted on exit
# or by hand:  git -C "$PYTORCH_SRC" apply pytorch-rocshmem-implicit-team.patch    (undo with: apply -R)
```

The patch file `pytorch-rocshmem-implicit-team.patch`:

```diff
diff --git a/torch/distributed/_symmetric_memory/_rocshmem_triton.py b/torch/distributed/_symmetric_memory/_rocshmem_triton.py
--- a/torch/distributed/_symmetric_memory/_rocshmem_triton.py
+++ b/torch/distributed/_symmetric_memory/_rocshmem_triton.py
@@ -26,7 +26,7 @@
 
 _ROCM_VERSION = tuple(int(v) for v in (torch.version.rocm or "0.0").split(".")[:2])
 # ROCm >= 10.4 rocSHMEM reduce, alltoall and broadcast take no team and use the world team.
-_ROCSHMEM_IMPLICIT_TEAM = _ROCM_VERSION >= (10, 4)
+_ROCSHMEM_IMPLICIT_TEAM = _ROCM_VERSION >= (10, 3)
 
 
 class RocshmemLibFinder:

```

Do not use the patch for commits older than `fe767764a8` (they still expect the `team` argument), or
with a PyTorch that already reports ROCm >= 10.4.

## Requirements

- Linux with ROCm (`/opt/rocm`), `hipcc`, `cmake`, `git`, `tar`, Python 3.12 (the script uses `python3`, override with `PYTHON`)
- 2 GPUs of the same architecture
- Internet access (GitHub, `download.pytorch.org`)
- `ninja` (`pip install ninja` if not installed; the script falls back to Makefiles for the rocSHMEM build only)

## 1. Set variables

```bash
export ROCM_PATH=${ROCM_PATH:-/opt/rocm}
export ARCH=gfx1250          # gfx942 (MI300X), gfx950 (MI350X/MI355X), gfx1250
export WORK=$PWD/work        # build/install/checkout location
export ROCSHMEM_SRC=/path/to/rocm-systems/projects/rocshmem   # on `develop`
export PYTORCH_SRC=$WORK/pytorch
export prefix=$WORK/rocshmem-install-$ARCH
mkdir -p "$WORK"
```

## 2. Build rocSHMEM

```bash
cmake -G Ninja -S "$ROCSHMEM_SRC" -B "$WORK/rocshmem-build-$ARCH" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
  -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DROCM_PATH="$ROCM_PATH" -DCMAKE_CXX_COMPILER="$ROCM_PATH/bin/hipcc" \
  -DGPU_TARGETS="$ARCH" -DBITCODE_GPU_ARCHS="$ARCH" \
  -DUSE_IPC=ON -DUSE_SDMA=OFF -DBUILD_TOOLS=OFF
cmake --build "$WORK/rocshmem-build-$ARCH" --parallel
cmake --install "$WORK/rocshmem-build-$ARCH"
test -s "$prefix/lib/librocshmem_device_$ARCH.bc" && echo OK
```

Takes ~2 min. Installs `librocshmem.a` and `librocshmem_device_$ARCH.bc`.

## 3. Build PyTorch against it

```bash
git clone --depth 1 https://github.com/pytorch/pytorch "$PYTORCH_SRC"
cd "$PYTORCH_SRC"
git submodule update --init --recursive --depth 1 -j 16 --force   # re-run if a fetch times out
python3 -m venv .venv-rocshmem && source .venv-rocshmem/bin/activate
python -m pip install --upgrade pip
python -m pip install --group dev
python -m pip install mkl-static mkl-include pytest expecttest hypothesis

# ROCm Triton wheel pinned by PyTorch CI
python -m pip install --index-url https://download.pytorch.org/whl/nightly \
  "triton-rocm==$(cat .ci/docker/triton_version.txt)+git$(head -c 8 .ci/docker/ci_commit_pins/triton.txt)"

export USE_ROCM=1 USE_NVSHMEM=1 PYTORCH_ROCM_ARCH="$ARCH"
export CMAKE_PREFIX_PATH="$prefix:$VIRTUAL_ENV"
python tools/amd_build/build_amd.py
python -m pip install --no-build-isolation -v -e .
```

Takes ~6-10 min on 256 cores. Check:

```bash
grep ^rocshmem_DIR build/CMakeCache.txt      # must point into $prefix
# build log should contain: "rocSHMEM found, building with rocSHMEM support for arches: $ARCH"
```

If the build fails on `__builtin_amdgcn_s_wait_asynccnt` (older ROCm), add
`-Ccmake.define.USE_ROCM_CK_GEMM=OFF -Ccmake.define.USE_ROCM_CK_SDPA=OFF` to the install command.

## 4. Run the tests

```bash
cd "$PYTORCH_SRC" && source .venv-rocshmem/bin/activate
export HIP_VISIBLE_DEVICES=0,1                 # two GPUs of $ARCH
export ROCSHMEM_LIB_DIR="$prefix/lib"          # selects the bitcode to test
export TRITON_CACHE_DIR=$(mktemp -d)           # avoid stale compiled kernels

# Sanity check: expect torch version, $ARCH, and the .bc path under $prefix
python - <<'PY'
import torch
from torch.distributed import _symmetric_memory as sm
from torch.distributed._symmetric_memory._rocshmem_triton import RocshmemLibFinder
assert torch.cuda.device_count() == 2 and sm.is_nvshmem_available()
print(torch.__version__, torch.version.hip, torch.cuda.get_device_properties(0).gcnArchName)
print(RocshmemLibFinder.find_device_library())
PY

suite=test/distributed/test_shmem_triton.py::SHMEMTritonTest
python -m pytest -vv -rs -x "$suite::test_triton_barrier" && python -m pytest -vv -rs "$suite"
```

The tests spawn their own ranks. Note: after one failure, the harness skips all later
tests ("Previous test failed"), so run a single test with `"$suite::<test_name>"` to isolate.
Skips for bf16/fp16 reduce are expected (unsupported by rocSHMEM).

## Last result (gfx1250)

Obtained with the script, which re-runs each failure in isolation so one crash does not hide later tests.
`develop` @ `69251a990d` with `pytorch-rocshmem-implicit-team.patch` applied (PyTorch `080fb45`, ROCm 10.3):
37 passed, 0 failed, 10 skipped.

- **Pass:** barrier, alltoall, broadcast, fence, get/get_nbi/get_ring, put, put_signal (add/set), quiet,
  signal_wait_until, wait_until, sync, team tests (constexpr/runtime non-world alltoall/broadcast),
  sum/min_max/prod reduce for float32, float64, int16, int32, int64
- **Skip (expected):** bf16/fp16/int8/uint8 reduce, unsupported by rocSHMEM
