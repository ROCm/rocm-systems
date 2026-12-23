#!/usr/bin/env python3
"""
rocSHMEM-from-Triton micro-benchmarks, mirroring the kernels of PyTorch's
test/distributed/test_shmem_triton.py (put, get, put_signal/signal_wait_until,
fence, quiet, barrier_all, sync_all, alltoall, broadcast, sum/min/max/prod reduce).

Each benchmark runs its operation `iters` times inside ONE kernel launch on a
(1,) grid (as the tests do) and is timed with GPU events, so the result is the
device-side cost per operation, independent of Python/launch overhead. It also
records, per compiled kernel, static code metrics (instruction count, VGPRs,
scratch, LDS, residual calls, code size) and the cold compile+first-launch time,
so inlining/codegen differences between two rocSHMEM device bitcode builds show
up even when the timings are inside the noise.

Usage (2 GPUs, run inside the PyTorch venv, ROCSHMEM_LIB_DIR selects the bitcode):
  ROCSHMEM_LIB_DIR=<prefix>/lib python pytorch_triton_bench.py --label A --out A_r1.json
Compare runs with pytorch_triton_bench_compare.py.
"""

import argparse
import json
import os
import re
import statistics
import sys
import tempfile
import time


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--label", required=True, help="name stored in the result file")
    p.add_argument("--out", required=True, help="result JSON path")
    p.add_argument("--reps", type=int, default=7, help="timed repetitions per benchmark")
    p.add_argument("--only", default="", help="regex; only run benchmarks whose name matches")
    p.add_argument("--list", action="store_true", help="list benchmark names and exit")
    p.add_argument("--gpus", default=os.environ.get("HIP_VISIBLE_DEVICES", "0,1"))
    p.add_argument("--dump-asm", default="", help="directory; write each kernel's amdgcn/llir there")
    p.add_argument("--iter-scale", type=float, default=1.0, help="multiply all iteration counts")
    return p.parse_args()


ARGS = _parse_args() if __name__ == "__main__" else None
if ARGS is not None:
    os.environ["HIP_VISIBLE_DEVICES"] = ARGS.gpus
    os.environ.setdefault("HSA_DISABLE_COREDUMP_ON_EXCEPTION", "1")
    os.environ.setdefault("PYTHONWARNINGS", "ignore")

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.distributed._symmetric_memory as symm_mem  # noqa: E402
import torch.distributed._symmetric_memory._shmem_triton as shmem_triton  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402
import triton.language as tl  # noqa: E402
from torch._C._distributed_c10d import _ShmemCompareOp, _ShmemSignalOp  # noqa: E402
from torch._inductor.runtime.triton_compat import triton  # noqa: E402
from torch.distributed._symmetric_memory._shmem_triton import requires_shmem  # noqa: E402

shmem = shmem_triton.get_shmem_backend_module()

# ------------------------------------------------------------------ kernels ---
# `iters` is excluded from specialization so one compile serves every iteration count.


@requires_shmem
@triton.jit(do_not_specialize=["iters"])
def k_put(dst, src, nelems, pe, iters):
    for _ in range(iters):
        shmem.put(dst, src, nelems, pe)


@requires_shmem
@triton.jit(do_not_specialize=["iters"])
def k_put_quiet(dst, src, nelems, pe, iters):
    for _ in range(iters):
        shmem.put(dst, src, nelems, pe)
        shmem.quiet()


@requires_shmem
@triton.jit(do_not_specialize=["iters"])
def k_get(dst, src, nelems, pe, iters):
    for _ in range(iters):
        shmem.get(dst, src, nelems, pe)


@requires_shmem
@triton.jit(do_not_specialize=["iters"])
def k_get_nbi_quiet(dst, src, nelems, pe, iters):
    for _ in range(iters):
        shmem.get_nbi(dst, src, nelems, pe)
        shmem.quiet()


@requires_shmem
@triton.jit(do_not_specialize=["iters"])
def k_pingpong(dst, src, size_bytes, flag, peer, sig_op, cmp_op, iters, FIRST: tl.constexpr):
    for i in range(1, iters + 1):
        if FIRST:
            shmem.putmem_signal_block(dst, src, size_bytes, flag, i, sig_op, peer)
            shmem.signal_wait_until(flag, cmp_op, i)
        else:
            shmem.signal_wait_until(flag, cmp_op, i)
            shmem.putmem_signal_block(dst, src, size_bytes, flag, i, sig_op, peer)


@requires_shmem
@triton.jit(do_not_specialize=["iters"])
def k_fence(iters):
    for _ in range(iters):
        shmem.fence()


@requires_shmem
@triton.jit(do_not_specialize=["iters"])
def k_quiet(iters):
    for _ in range(iters):
        shmem.quiet()


@requires_shmem
@triton.jit(do_not_specialize=["iters"])
def k_barrier_all(iters):
    for _ in range(iters):
        shmem.barrier_all()


@requires_shmem
@triton.jit(do_not_specialize=["iters"])
def k_sync_all(iters):
    for _ in range(iters):
        shmem.sync_all()


@requires_shmem
@triton.jit(do_not_specialize=["iters"])
def k_alltoall(team, dst, src, nelems_per_pe, iters):
    for _ in range(iters):
        shmem.alltoall(team, dst, src, nelems_per_pe)


@requires_shmem
@triton.jit(do_not_specialize=["iters"])
def k_broadcast(team, dst, src, nelems, pe_root, iters):
    for _ in range(iters):
        shmem.broadcast(team, dst, src, nelems, pe_root)


@requires_shmem
@triton.jit(do_not_specialize=["iters"])
def k_reduce(team, dst, src, nreduce, iters, OP: tl.constexpr):
    for _ in range(iters):
        shmem.reduce(team, dst, src, nreduce, OP)


# --------------------------------------------------------- benchmark matrix ---
KB, MB = 1 << 10, 1 << 20
REDUCE_DTYPES = {
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "float32": torch.float32,
    "float64": torch.float64,
}


def _fmt_size(n):
    return f"{n // MB}MB" if n >= MB else (f"{n // KB}KB" if n >= KB else f"{n}B")


def _iters_for_bytes(n):
    return 2000 if n <= 4 * KB else 500 if n <= 64 * KB else 50 if n <= 4 * MB else 8


def build_matrix():
    """List of dicts: name, kind, plus kind-specific fields."""
    m = []
    for n in (8, 1 * KB, 64 * KB, 4 * MB, 64 * MB):
        m.append(dict(name=f"put_{_fmt_size(n)}", kind="put", nbytes=n, iters=_iters_for_bytes(n)))
        m.append(dict(name=f"get_{_fmt_size(n)}", kind="get", nbytes=n, iters=_iters_for_bytes(n)))
    for n in (8, 64 * KB, 4 * MB):
        m.append(dict(name=f"put_quiet_{_fmt_size(n)}", kind="put_quiet", nbytes=n,
                      iters=_iters_for_bytes(n)))
        m.append(dict(name=f"get_nbi_quiet_{_fmt_size(n)}", kind="get_nbi_quiet", nbytes=n,
                      iters=_iters_for_bytes(n)))
    m.append(dict(name="put_signal_pingpong_8B", kind="pingpong", nbytes=8, iters=1000))
    for k in ("fence", "quiet", "barrier_all", "sync_all"):
        m.append(dict(name=k, kind=k, iters=1000))
    for n in (2, 64, 1024, 65536):  # int64 elements per PE / total, as in the tests
        it = 500 if n <= 1024 else 50
        m.append(dict(name=f"alltoall_int64_{n}", kind="alltoall", n=n, iters=it))
        m.append(dict(name=f"broadcast_int64_{n}", kind="broadcast", n=n, iters=it))
    for op in ("sum", "min", "max", "prod"):
        for dt in REDUCE_DTYPES:
            m.append(dict(name=f"reduce_{op}_{dt}_3", kind="reduce", op=op, dtype=dt, n=3,
                          iters=500))
    for dt in REDUCE_DTYPES:
        for n in (1024, 65536):
            m.append(dict(name=f"reduce_sum_{dt}_{n}", kind="reduce", op="sum", dtype=dt, n=n,
                          iters=300 if n <= 1024 else 30))
    for op in ("min", "max", "prod"):
        for n in (1024, 65536):
            m.append(dict(name=f"reduce_{op}_float32_{n}", kind="reduce", op=op,
                          dtype="float32", n=n, iters=300 if n <= 1024 else 30))
    return m


# ------------------------------------------------------------------ helpers ---
def static_info(k):
    """Static code metrics of a Triton CompiledKernel (best effort)."""
    out = {}
    try:
        asm = k.asm.get("amdgcn", "") or ""
        instr = calls = funcs = 0
        for line in asm.splitlines():
            s = line.strip()
            if not s or s.startswith((".", ";", "//")) or s.endswith(":"):
                continue
            instr += 1
            if s.startswith(("s_swappc", "s_call", "s_setpc")):
                calls += 1
        funcs = len(re.findall(r"@function", asm))
        # Instructions of the kernel function itself (the asm also carries every other
        # function of the linked library, which only adds noise to a comparison).
        kinstr, inside = 0, False
        for line in asm.splitlines():
            s = line.strip()
            if not inside:
                inside = s.startswith(f"{k.name}:")
                continue
            if s.startswith(".Lfunc_end"):
                break
            if s and not s.startswith((".", ";", "//")) and not s.endswith(":"):
                kinstr += 1
        out["kernel_instr"] = kinstr
        m = re.search(r";\s*ScratchSize:\s*(\d+)", asm)
        out.update(instr_total=instr, calls=calls, functions=funcs,
                   scratch=int(m.group(1)) if m else None)
    except Exception as e:  # noqa: BLE001
        out["asm_error"] = repr(e)
    for attr in ("n_regs", "n_spills"):
        try:
            out[attr] = int(getattr(k, attr))
        except Exception:  # noqa: BLE001
            pass
    try:
        out["lds"] = int(k.metadata.shared)
    except Exception:  # noqa: BLE001
        pass
    try:
        out["hsaco_bytes"] = len(k.kernel)
    except Exception:  # noqa: BLE001
        pass
    return out


def _sync():
    torch.cuda.synchronize()


def worker(rank, world, args_d, store_file, tmp_cache):
    os.environ["TRITON_CACHE_DIR"] = tmp_cache
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    store = dist.FileStore(store_file, world)
    dist.init_process_group(backend="nccl", store=store, rank=rank, world_size=world, device_id=dev)
    symm_mem.set_backend("NVSHMEM")
    group = dist.distributed_c10d._get_default_group().group_name
    peer = 1 - rank

    SET = int(_ShmemSignalOp.SET)
    EQ = int(_ShmemCompareOp.EQ)

    MAXB = 64 * MB
    src_buf = symm_mem.empty(MAXB, dtype=torch.int8, device=dev).fill_(1)
    dst_buf = symm_mem.empty(MAXB, dtype=torch.int8, device=dev).fill_(0)
    symm_mem.rendezvous(src_buf, group=group)
    hdl = symm_mem.rendezvous(dst_buf, group=group)
    flag = hdl.get_signal_pad(rank, (1,), dtype=torch.int64)
    dist.barrier()

    only = re.compile(args_d["only"]) if args_d["only"] else None
    scale = args_d["iter_scale"]
    results = {}
    seen_kernels = {}

    for b in build_matrix():
        if only and not only.search(b["name"]):
            continue
        kind = b["kind"]
        iters = max(2, int(b["iters"] * scale))
        active = (rank == 0)  # one-sided ops: rank 0 initiates; collectives: all ranks
        reset = None

        if kind in ("put", "get", "put_quiet", "get_nbi_quiet"):
            n = b["nbytes"]
            dst, src = dst_buf[:n], src_buf[:n]
            kern = {"put": k_put, "get": k_get, "put_quiet": k_put_quiet,
                    "get_nbi_quiet": k_get_nbi_quiet}[kind]
            def launch(it, kern=kern, dst=dst, src=src, n=n):
                return kern[(1,)](dst, src, n, peer, it)
        elif kind == "pingpong":
            n = b["nbytes"]
            dst, src = dst_buf[:n], src_buf[:n]
            active = True
            def launch(it, dst=dst, src=src, n=n):
                return k_pingpong[(1, 1, 1)](dst, src, n, flag, peer, SET, EQ, it, FIRST=(rank == 0))
            def reset():
                flag.zero_()
        elif kind in ("fence", "quiet", "barrier_all", "sync_all"):
            kern = {"fence": k_fence, "quiet": k_quiet, "barrier_all": k_barrier_all,
                    "sync_all": k_sync_all}[kind]
            active = True
            collective = kind in ("barrier_all", "sync_all")
            def launch(it, kern=kern, collective=collective):
                if collective:
                    return kern[(1,)](it, launch_cooperative_grid=True)
                return kern[(1,)](it)
            if not collective:
                active = (rank == 0)
        elif kind in ("alltoall", "broadcast"):
            n = b["n"]
            tot = n * world if kind == "alltoall" else n
            dst = dst_buf.view(torch.int64)[:tot]
            src = src_buf.view(torch.int64)[:tot]
            active = True
            def launch(it, kind=kind, dst=dst, src=src, n=n):
                if kind == "alltoall":
                    return k_alltoall[(1,)](0, dst, src, n, it, launch_cooperative_grid=True)
                return k_broadcast[(1,)](0, dst, src, n, 0, it, launch_cooperative_grid=True)
        elif kind == "reduce":
            dt = REDUCE_DTYPES[b["dtype"]]
            n = b["n"]
            dst = dst_buf.view(dt)[:n]
            src = src_buf.view(dt)[:n]
            active = True
            def launch(it, dst=dst, src=src, n=n, op=b["op"]):
                return k_reduce[(1,)](0, dst, src, n, it, OP=op, launch_cooperative_grid=True)
        else:
            raise RuntimeError(kind)

        # Cold call: compile + first launch (1 iteration).
        if reset:
            reset()
        dist.barrier()
        t0 = time.perf_counter()
        k = launch(1) if active else None
        if not active:
            # Non-initiating rank still compiles nothing; keep ranks in step.
            pass
        _sync()
        cold = time.perf_counter() - t0
        dist.barrier()
        new_kernel = k is not None and id(k) not in seen_kernels
        if k is not None:
            seen_kernels[id(k)] = k

        # Warm-up.
        if reset:
            reset()
        dist.barrier()
        if active:
            launch(max(2, iters // 10))
        _sync()
        dist.barrier()

        times = []
        for _ in range(args_d["reps"]):
            if reset:
                reset()
            dist.barrier()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            if active:
                launch(iters)
            e.record()
            _sync()
            times.append(s.elapsed_time(e) * 1000.0 / iters)  # us per operation
            dist.barrier()

        if rank == 0:
            r = dict(kind=kind, iters=iters, us=times, median_us=statistics.median(times),
                     min_us=min(times), cold_s=cold if new_kernel else None)
            if kind in ("put", "get", "put_quiet", "get_nbi_quiet"):
                r["nbytes"] = b["nbytes"]
                r["GBps_at_median"] = b["nbytes"] / (r["median_us"] * 1e-6) / 1e9
            if k is not None:
                r["static"] = static_info(k)
                if args_d.get("dump_asm"):
                    os.makedirs(args_d["dump_asm"], exist_ok=True)
                    for ext in ("amdgcn", "llir"):
                        txt = k.asm.get(ext)
                        if txt:
                            with open(os.path.join(args_d["dump_asm"], f"{b['name']}.{ext}"), "w") as f:
                                f.write(txt)
            results[b["name"]] = r
            print(f"  {b['name']:34s} {r['median_us']:12.3f} us/op"
                  + (f"   cold {cold:6.2f}s" if new_kernel else ""), flush=True)

    if rank == 0:
        with open(args_d["out"], "w") as f:
            json.dump(dict(label=args_d["label"], lib=os.environ.get("ROCSHMEM_LIB_DIR"),
                           torch=torch.__version__, triton=triton.__version__,
                           arch=torch.cuda.get_device_properties(0).gcnArchName,
                           results=results), f, indent=1)
    dist.barrier()
    dist.destroy_process_group()


def main():
    if ARGS.list:
        for b in build_matrix():
            print(b["name"])
        return 0
    lib = os.environ.get("ROCSHMEM_LIB_DIR")
    if not lib:
        print("ROCSHMEM_LIB_DIR must point at the rocSHMEM install under test", file=sys.stderr)
        return 2
    assert torch.cuda.device_count() == 2, f"need exactly 2 visible GPUs, got {torch.cuda.device_count()}"
    print(f"label={ARGS.label} lib={lib}", flush=True)
    with tempfile.TemporaryDirectory(prefix="rocshmem-bench-") as d:
        store_file = os.path.join(d, "store")
        cache = os.path.join(d, "triton-cache")  # cold cache every run: compile cost is measured
        args_d = dict(label=ARGS.label, out=os.path.abspath(ARGS.out), reps=ARGS.reps,
                      only=ARGS.only, iter_scale=ARGS.iter_scale,
                      dump_asm=os.path.abspath(ARGS.dump_asm) if ARGS.dump_asm else "")
        mp.spawn(worker, args=(2, args_d, store_file, cache), nprocs=2, join=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
