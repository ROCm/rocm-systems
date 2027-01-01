# IR_test — Comprehensive functional test for `librccl_device.bc`

`IR_test` verifies the APIs of `nccl_device_wrapper__impl.h` listed below,
covering the full bitcode path end-to-end: C-ABI thunks → vtable dispatch →
per-implementation device code. It runs on real GPU hardware as a **GoogleTest**
binary (`IRDeviceTest.*`), so it integrates with `--gtest_filter`, the RCCL
`test_runner`, and the pytest harness in `test/ir-device/`.

## Files

| File | Purpose |
|------|---------|
| `IR_test.cpp` | GoogleTest source — GPU kernels + `TEST_F(IRDeviceTest, …)` cases |
| `IR_gin_mpi_test.cpp` | Multi-rank cases (`IRGinBarrierMPITest.*`) that need MPI, the host library and GIN |

The build (`hipcc` at `-O0`, with the bitcode routed to the AMDGPU device-side
LTO link) and the run are driven by the pytest harness in `test/ir-device/`.

## APIs tested

| GTest case | API / group |
|------------|-------------|
| `A_GetPeerPointerTeam` | `ncclGetPeerPointerTeam` — 20 pointer-arithmetic cases |
| `A2_SessionSizeGetters` | `ncclLsaBarrierSession_C_size`, `ncclGinBarrierSession_C_size`, `ncclBarrierSession_C_size` and their `_C_alignof` peers, and `ncclGin_C_sizeof`/`_alignof`, match the struct sizes and alignments |
| `A3_ResourceBufferPeerPointerShim` | `ncclGetResourceBufferPeerPointer_X` — the flattened team reaches the peer-pointer math in `{nRanks, rank, stride}` order |
| `B1_CoopInitThread` | `ncclCoopAnyInitThread` + `ncclCoopSize/ThreadRank/NumThreads` |
| `B2_CoopInitWarp` | `ncclCoopAnyInitWarp` + accessors |
| `B3a_…/B3b_…/B3c_…/B3d_…/B3e_CoopInitLanes_*` | `ncclCoopAnyInitLanes` with full, sparse, single-bit and lane-63 masks, and a lanes 32-63 mask that sizes the group 32 on wave64 and 0 on wave32 |
| `B3f_CoopTileLaneMask_AlignedGroupOfFour` | `ncclCoopTile<4>::laneMask()` returns each lane's aligned group of four lanes |
| `B3g_CoopCoalesced_PartialWaveActiveLanes` | `__activemask()` and `ncclCoopGetLaneMask(ncclCoopCoalesced())` after `nccl_device_wrapper.h`: with lanes 0-3, 40-47 and 63 of a wave64 active (0-3, 20-27 and 31 on wave32), every active lane reads exactly that mask |
| `B4a_…/B4b_CoopInitWarpSpan_*` | `ncclCoopAnyInitWarpSpan` — 1-warp and 2-warp spans |
| `B5_CoopInitCta` | `ncclCoopAnyInitCta` — block sizes 64 and 128 |
| `B6_CoopSync` | `ncclCoopSync` — all five coop types |
| `B7a_LsaBarrierSessionStructural` | `ncclLsaBarrierSession_C` sizeof / alignment |
| `B7b_LsaBarrierSessionRuntime` | multi-rank `ncclLsaBarrierSession{Init,Arrive,Wait,Sync}` — **SKIP** (require a live `ncclDevComm`) |
| `B7c_LsaBarrierSessionDestroyPersistsEpoch` | `ncclLsaBarrierSession{Init,Sync,Destroy}` on a one-rank stand-in `ncclDevComm` — Destroy persists the epoch the next session starts from |
| `B7d_LsaBarrierSessionDestroyMultiThreadCoop` | B7c with a warp coop and a CTA coop — every thread sees the persisted epoch when Destroy returns |
| `B7e_LsaBarrierSessionInitHTeamOrder` | `ncclLsaBarrierSessionInitH_P` keeps a four-rank team's `{nRanks, rank, stride}` order and reads the epoch through the handle pointer |
| `C1c_GinBarrierSessionInitPTeamOrder` | `ncclGinBarrierSessionInit_P` keeps the team's `{nRanks, rank, stride}` and the handle's `{signal0, unused}` order, on a stand-in `ncclDevComm` with one GIN proxy connection |
| `C2c_BarrierSessionInitPTeamOrder` | `ncclBarrierSessionInit_P` keeps the inner and outer teams' order and builds no dense GIN barrier, on the same stand-in |

`IR_gin_mpi_test` runs under `mpirun` with two or more ranks, one GPU per rank:

| GTest case | API / group |
|------------|-------------|
| `C1_GinBarrierSession_TwoRanks` | `ncclGinBarrierSession{Init,Sync}` — rail GIN barrier |
| `C2_CompositeBarrierSession_TwoRanks` | `ncclBarrierSession{Init,Sync}` — LSA + GIN barrier |
| `C3_WorldBarrierSessionP_TwoRanks` | `ncclBarrierSessionInitWorld_P`, `ncclBarrierSessionSync_P` — world hybrid barrier with the Put fence |
| `C4_GinDataPathP_TwoRanks` | `ncclGinPut_P`, `PutValue_P` (including sizes other than 1, 2, 4 and 8, which send nothing), `Signal_P`, `Flush_P`, the signal and counter `Read`/`Wait`/`Reset` shims, and the `ncclGin_C_*` context shims |
| `C5_GinBarrierSessionP_TwoRanks` | `ncclGinBarrierSession{Init,Sync}_P`, `ncclDevComm_WorldGinBarrier_P` — world GIN barrier, with and without the Put fence |

## Prerequisites

1. **ROCm** installed (default `/opt/rocm`).
2. **RCCL CMake build** run at least once to populate the hipify-staged headers
   and generate `nccl.h` / `rccl.h`:
   ```bash
   cmake -B build/release -DNCCL_EMIT_LLVM_IR=ON -DBITCODE_LIB_ARCH=<arch> .
   cmake --build build/release
   ```
3. **`librccl_device.bc`** present at `build/release/lib/librccl_device.bc`
   (built by the `llvm_ir` CMake target, enabled by `-DNCCL_EMIT_LLVM_IR=ON`).

## Running

The test is built and run through the pytest harness, which compiles
`IR_test.cpp` once (auto-emitting `librccl_device.bc` if it is missing) and then
runs the GoogleTest cases, skipping cleanly when prerequisites are absent:

```bash
cd test/ir-device
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# Typical invocation on a gfx942 machine:
ARCH=gfx942 pytest -v
```

### Environment variables

The harness reads these (see `test/ir-device/tests/conftest.py`):

| Variable | Default | Description |
|----------|---------|-------------|
| `ARCH` | `gfx942` | `--offload-arch` passed to `hipcc` and expected bitcode target |
| `ROCM_PATH` | `/opt/rocm` | ROCm installation root |
| `RCCL_BUILD` | `<repo>/build/release` | RCCL CMake build directory |
| `GTEST_ROOT` | `$RCCL_BUILD/gtest` | GoogleTest install prefix (`include/` + `lib{,64}/libgtest.a`) |
| `IR_OUTDIR` | `<workdir>/ir_test_build` | Directory for the compiled test binary |

To run the compiled binary directly (after a pytest run leaves it under
`IR_OUTDIR`), invoke it with a `--gtest_filter`, e.g.:

```bash
ir_test_build/IR_test.exe --gtest_filter=IRDeviceTest.B6_CoopSync
```

## Expected output

Standard GoogleTest output, e.g.:

```
[IR_test] device 0: AMD Instinct MI300X  warpSize=64
[==========] Running 12 tests from 1 test suite.
[ RUN      ] IRDeviceTest.A_GetPeerPointerTeam
[       OK ] IRDeviceTest.A_GetPeerPointerTeam (3 ms)
...
[ RUN      ] IRDeviceTest.B7b_LsaBarrierSessionRuntime
[  SKIPPED ] IRDeviceTest.B7b_LsaBarrierSessionRuntime (0 ms)
[==========] 12 tests ran.
[  PASSED  ] 11 tests.
[  SKIPPED ] 1 test.
```

Exit code `0` = all run cases passed (skips do not fail); `1` = at least one
failure.
