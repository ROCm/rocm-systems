# Run a gfx950 guest with local peers

This check boots the stock AMDGPU driver, initializes ROCr and runs a HIP
kernel on each GPU. Each requester reaches the previous GPU in a ring.
The kernel performs a successful and an unsuccessful system-scope CAS32,
adds a value wider than 32 bits with ADD64 and stores all three original
values in peer memory. The owner checks the results and an adjacent guard
word after peer access is disabled. The payload uses ordinary `hipMalloc`.
It also checks that HIP reports 4 MiB of L2 on every GPU. Iris uses
this value when selecting a matrix multiplication kernel.

The probe times each launch with HIP events and requires a finite, positive
duration. ROCr calibrates event timestamps using KFD clock samples. On
gfx950, each capture latches the same 100 MHz clock that the command
processor uses for profiling. In functional mode this clock advances with
host time.

The functional MI350X profile exposes one XCC, one AID and two PCIe SDMA
engines. The driver programs the compute queues and user SDMA rings directly.
Use CPU page-table updates, direct firmware loading and the compute-only
IP mask in the guest script. These settings exercise KFD with hardware scheduling, power
management and GPU recovery disabled. Disable compute wave save and restore
(CWSR) for direct scheduling on gfx942 and gfx950. These profiles drain
resident work and publish its read pointer before releasing an HQD. They
do not serialize a partially executed wave into a guest context-save area.

## Run the stock-driver guest

Start in the rocjitsu source directory with a [VFIO build](qemu-vfio.md#build-the-vfio-user-server).
Follow the [system CTS guest recipe](https://github.com/ROCm/rocjitsu-test-corpus/blob/bddf3ee6fd3a94d8da1791f54de3273ff5a22094/corpus/system-cts/guest/README.md)
through the stock image build. Pass its `CORPUS`, `GUEST_WORK` and `guest_sdk`
paths to the same script used by the Release CI lane. The script uses Bash,
Python 3, GNU cpio and gzip. The last argument selects the number of GPUs.

```bash
tests/vmm/run-gfx950-peer-atomics.sh "$CORPUS" "$GUEST_WORK" "$guest_sdk" \
  build-vfio/tools/rocjitsu/rocjitsu 2
```

The script appends the gfx950 HIP payload and firmware fixtures to a copy
of the stock initramfs. It reuses the CTS image's module loader and library
paths. The guest driver parses the synthetic firmware headers, and the
simulator implements the queue protocols without executing their sentinel
payloads. The emulation image uses the CTS RLC v2 extension and v1 MEC
and SDMA headers with empty jump tables. Revision 1 can produce a warning
that MEC does not support SDMA queue counters at teardown. The stock
driver also logs `Unsupported on sched_policy: 2` at process release.

Each GPU pair has a functional link in the generated configuration.
The guest driver discovers its peers under a common PCIe switch and builds
the KFD topology. The launcher checks the payload PASS marker and a separate
marker that `/init` emits after the probe exits successfully.

Check `run/guest.log` under the printed work directory for one result
per GPU and `run/server.log` for queue faults. GC-info 2.1 supplies
the configured L1 per CU and L2 per XCD in KiB. HIP should report
4,194,304 bytes of L2 for this single-XCD profile. CAS32 should return
5 then 8. ADD64 should return `0x3100000007`. Each owner should read
`8 0xfee1face 0x3200000008`. This probe isolates the peer memory path.

## Run Iris collectives

Prepare the [XIO wheel](qemu-vfio.md#iris-sdma-queues-in-a-guest) and
[offline environment](qemu-vfio.md#load-an-offline-iris-environment).
Apply both XIO patches to `3d46d7e24561` for Iris `7c95dce7d681`. The
copy-engine all-reduce uses the `sdma_ep.Tile` binding from that revision.
The 128-row FP16 checks used TritonBLAS
`55f5c53f86ee`, Triton 3.6, PyTorch 2.11.0+rocm7.1 with its bundled
RCCL, and HIP and ROCr from ROCm 7.14. Put the selected TritonBLAS
package first on the Python path. Device-initiated all-gather uses its
wait API.

For that combination of SDK and PyTorch wheel, put `/opt/rocm/lib` first
on `LD_LIBRARY_PATH` and set `LD_PRELOAD=libamdhip64.so:libhsa-runtime64.so`
so every worker uses the guest SDK's HIP and ROCr.

Retain the stock driver settings from the peer probe. Match the
configured `vram_aperture_bytes` to the kernel's `amdgpu.vramlimit`
in MiB. The following sizes worked for the model projections. Guest
RAM includes the writable tmpfs and space for each worker to load RCCL.
Allow additional host memory for all VRAM apertures and the simulator.

| GPUs | Guest RAM | vCPUs | Guest `/tmp` limit | VRAM per GPU |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 64 GiB | 4 | 12 GiB | 4–8 GiB |
| 8 | 160 GiB | 12 | 48 GiB | 4 GiB |

Use `--tcg-cpu max` and `--shutdown-timeout 60` on the launcher.
Allow time for imports and compilation in the guest's `timeout` and
for boot and shutdown in the host's `timeout`. The launcher's
`--probe-timeout` only limits capability checks before boot.

* On eight GPUs, set `HSA_ENABLE_SDMA=0` in the guest. This leaves the
  16 SDMA queue slots on each GPU available to XIO for a host queue
  and a device queue per rank. Iris still submits SDMA packets through
  XIO. Two GPUs can use ROCr's default.
* For the Llama 3 70B projections, set `ROC_GLOBAL_CU_MASK=0xffffff`
  before initializing HIP. The 24 visible CUs make this version of the
  selector choose a 32-row tile. With 36 CUs it selects 256 rows and
  Iris skips the 128-row copy-engine gather. Leave the mask unset for
  DeepSeek V3 and Llama 4 Scout.

### Run the Iris test corpus

The rocjitsu-test-corpus Iris suite includes gfx942 and gfx950 two- and
eight-rank points and three two-rank gfx1250 TDM collectives. Generate a
configuration from the matching device profile in the rocjitsu tree.

```sh
python3 scripts/make-iris-config.py --target gfx950 --ranks 8 \
  --output /tmp/iris-gfx950-8.json
```

Supply the generated file to the VFIO launcher or to `rocjitsu --daemon`.
Use `amdgpu.vramlimit=4096` with the generated 4 GiB BAR. For gfx942,
install the distribution's GC 9.4.3 and SDMA 4.4.2 firmware in the
guest. For gfx1250, use the stock MES guest settings in
`docs/qemu-vfio.md`. The corpus checkout's `corpus/iris/README.md`
lists the Python packages, XIO build and pytest commands for each mode.

### Check both copy-engine paths

For two GPUs with 4 GiB of VRAM each, use this as the guest workload
in place of the peer probe. It assumes Iris at `/work/iris` and the
Python environment on `PATH`. Give the guest command 1100 seconds.
Run the launcher under `timeout --foreground 1200s` and pass
`--expect-log "Iris copy-engine smoke PASS"`.
All-reduce multiplies a local shard of width 1024. All-gather multiplies
the concatenated shards of width 2048.

```sh
set -eu
cd /work/iris
export IRIS_GPU_ARCH=mi355x IRIS_ALLOCATOR=torch
export NCCL_CUMEM_ENABLE=0 NCCL_MAX_NCHANNELS=2
export GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
python benchmark/ops/bench_matmul_all_reduce_copy_engine.py \
  --benchmark_format=json --benchmark_out=/tmp/ar.json \
  --benchmark_filter='^matmul_all_reduce_copy_engine$' \
  --axis_num_ranks=2 --axis_M=128 --axis_N=7168 --axis_K=1024 \
  --axis_dtype=fp16 --axis_variant=two_shot --axis_prepost=0 \
  --heap_size=201326592 --n_warmup=0 --n_repeat=1
python benchmark/ops/bench_all_gather_matmul_copy_engine.py \
  --benchmark_format=json --benchmark_out=/tmp/ag.json \
  --benchmark_filter='^all_gather_matmul_copy_engine_device$' \
  --axis_num_ranks=2 --axis_M=128 --axis_N=7168 --axis_K=2048 \
  --axis_dtype=fp16 --heap_size=201326592 --n_warmup=0 --n_repeat=1
python - <<'PY'
import json
import math
from pathlib import Path

ar, = json.loads(Path('/tmp/ar.json').read_text())
ag, = json.loads(Path('/tmp/ag.json').read_text())
for row in (ar, ag):
    assert row['world_size'] == 2 and not row.get('skipped')
    ms, = row['all_times_ms']
    assert math.isfinite(ms) and ms > 0
assert ar['counters']['row_major'] == 1 and ar['counters']['transfer_rects'] > 0
assert ag['counters']['device_initiated'] == 1
print('Iris copy-engine smoke PASS')
PY
```

The smoke check validates kernel selection and timing. For a numerical
check, use signed FP16 inputs drawn from {-1, 0, 1}, initialize the
output to NaNs before each invocation and compare every rank to an
independent FP32 product. Sum the shard products for all-reduce. For
all-gather, concatenate the input shards along K before multiplying.
Check that the reference and the partial sums fit exactly in FP16.

The two- and eight-rank runs covered all seven 128-row projections
across those three model families. Each projection ran the following variants.

| Operation | Variants |
| --- | --- |
| All-gather matmul | `tritonblas_rcclbaseline`, `hbm_buffer`, `copy_engine_device` |
| Matmul all-reduce | `pytorchbaseline`, `tritonblas_rcclbaseline`, `two_shot`, `copy_engine_device_two_shot`, `copy_engine_device_two_shot_gpu_init`, `copy_engine_device_two_shot_prepost` |

HIP event times in functional mode measure emulator time.

### Check standalone all-to-all and reduce-scatter

Iris `7c95dce7d681` distributes reduce-scatter tiles by walking down
each group of tile rows before moving to the next column. Its example
checks ownership in row-major order. With two ranks and a 96 × 128
input, each rank owns one column of three tiles, so the example checks
the wrong locations on both ranks.

Apply the example fix to the Iris source used in the offline image
before packing it. The checker compares the entire output on each rank,
including the zeros in tiles owned by other ranks. From the rocjitsu
directory, with `IRIS` pointing to that Iris checkout, run

```bash
fix="$PWD/patches/iris/reduce-scatter-example-tile-order.patch"
git -C "$IRIS" apply --check "$fix" && git -C "$IRIS" apply "$fix"
```

Use this as `/work/run` in the offline guest with the Python environment
on `PATH`. Set `ranks` to the number of VFIO GPUs. Allow 1100 seconds
for the guest command and 1200 seconds for the launcher. Pass
`--expect-log 'Iris standalone collectives PASS'` to the launcher.
Gloo coordinates the workers over loopback. Iris runs the collectives
on the GPUs.

| Ranks | Guest RAM | vCPUs | VRAM per GPU |
| ---: | ---: | ---: | ---: |
| 2 | 24 GiB | 4 | 4 GiB |
| 4 | 32 GiB | 6 | 1 GiB |
| 8 | 64 GiB | 12 | 1 GiB |

```sh
set -eu
cd /work/iris
ranks=2
export GLOO_SOCKET_IFNAME=lo
if [ "$ranks" -eq 8 ]; then export HSA_ENABLE_SDMA=0; fi
for example in 26_ccl_all_to_all 27_ccl_reduce_scatter; do
  python -m torch.distributed.run --nproc-per-node="$ranks" --master-addr=127.0.0.1 \
    "examples/$example/example.py" -m 96 -n 128 --heap_size 134217728 --validate
done
python -m torch.distributed.run --nproc-per-node="$ranks" --master-addr=127.0.0.1 \
  examples/27_ccl_reduce_scatter/example.py -m 137 -n 145 --heap_size 134217728 --validate
echo 'Iris standalone collectives PASS'
```

The second reduce-scatter shape has 15 tiles. It exercises partial tiles
on both axes, a short final group of tile rows and an uneven split across
ranks. For this workload, each directed peer pair in `server.log` should
have 24,576 committed write bytes from all-to-all (96 × 128 FP16 values).
Each requester should also read its assigned reduce-scatter tiles from
every other GPU.
