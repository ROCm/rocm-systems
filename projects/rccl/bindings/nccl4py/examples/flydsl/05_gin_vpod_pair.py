#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""One GPU on each of two hosts of an MI450 vPOD: every path between them.

In a vPOD, GPUs on different hosts are joined by the scale-up fabric. RCCL
puts them in one LSA team, so a kernel can load from and store to the other
host's GPU memory directly, and, with the fabric-pod opt-ins, Anvil SDMA
copies into it. This example checks that the two ranks really are such a
pair, then moves data between them every way it can, on one communicator:

* ``store``: CTAs store into the peer's window through its LSA pointer and
  raise a flag there;
* ``load``: CTAs load the peer's source buffer through its LSA pointer;
* ``sdma``: GIN put + signal on a device communicator pinned to Anvil SDMA;
* ``proxy``: the same on one pinned to GIN proxy, over the NIC (opt-in with
  ``--paths``, for comparison; it needs a NIC that reaches the GPU).

Before any transfer, each rank checks that the peer is on another host
(``NCCL_HOSTID`` or the host name), that both GPUs are in one LSA team, and
that each GIN path's backend came up. Outside one vPOD the run reports
itself unavailable (``SKIP``), or fails with ``--require``. Then, per size:
the data each side received against the sender's pattern, one-way latency
(a put + flag or put + signal ping-pong; for ``load``, one read of the
buffer) and bandwidth, timed with the device's constant-rate counter, and
finally every GIN signal counter against what the host expects.

One launcher per host, the same arguments on both; ``HIP_VISIBLE_DEVICES``
picks the GPU. ``--rendezvous`` is an address of host A that both hosts
reach (on some nodes a host's own name resolves to a link-local address, so
an IP is safer)::

    python 05_gin_vpod_pair.py --nodes 2 --node-rank 0 --rendezvous 10.0.0.1:29500  # host A
    python 05_gin_vpod_pair.py --nodes 2 --node-rank 1 --rendezvous 10.0.0.1:29500  # host B

The launcher sets ``RCCL_GIN_ANVIL_FABRIC_POD=1`` and
``RCCL_GIN_ANVIL_FABRIC_MEM=1`` unless they are already set. To try the
paths on two GPUs of one node instead (no fabric, no vPOD)::

    python 05_gin_vpod_pair.py --same-host
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm

import nccl.core as nccl
from nccl.bindings import nccl as _nccl_bindings
from nccl.core.device import flydsl as rccl_fly

from gin_harness import (BACKENDS, COOP_BYTES, FLAG_BYTES, LSA_MAX_BLOCKS, LSA_THREADS,
                         NET_BYTES, NUM_SIGNALS, GinRank, GinUnavailable, _clock, _halves,
                         _store_lsa_time, _u64, add_node_args, devcomm_to_device, human,
                         lsa_shape, node_kwargs, on_host, ops, pattern, probe_devcomm, run_meta,
                         run_ranks, zero_, zeros)

MIB = 1 << 20
SIZES = (8, 4096, 65536, MIB, 16 * MIB)
PATHS = ("store", "load", "sdma", "proxy")
GIN_PATHS = {"sdma": nccl.NcclGinType(BACKENDS["sdma"]),
             "proxy": nccl.NcclGinType(BACKENDS["proxy"])}
HOST_ID_BYTES = 128
POD_OPT_INS = {"RCCL_GIN_ANVIL_FABRIC_POD": "1", "RCCL_GIN_ANVIL_FABRIC_MEM": "1"}


def _local_host_id():
    """This host's id: NCCL_HOSTID, else hostname plus Linux boot_id (as RCCL hashes)."""
    if os.environ.get("NCCL_HOSTID"):
        return os.environ["NCCL_HOSTID"]
    name = socket.gethostname()
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            boot_id = f.read().strip()
    except OSError:
        return name
    return f"{name}\x1f{boot_id}" if boot_id else name


# ---------------------------------------------------------------------------
# Load kernel: LSA_THREADS per CTA; CTA b reads chunk b of the peer's source
# ---------------------------------------------------------------------------

LOAD_UNROLL = 8     # reads each thread keeps in flight; a remote read takes microseconds


def _make_load(vec, unroll):
    words, shift = vec // 4, vec.bit_length() - 1

    def copy_group(src, dst, e):
        # All the reads, then all the stores, so the reads overlap. FlyDSL rewrites
        # control flow only in the kernel body; this loop unrolls when traced.
        offs = [_u64(e + k * LSA_THREADS) << shift for k in range(unroll)]
        vals = [fx.generic_load(ops.as_global_ptr(src + o), dtype=fx.Int32, count=words)
                for o in offs]
        for o, v in zip(offs, vals):
            fx.generic_store(ops.as_global_ptr(dst + o), v)

    @flyc.kernel
    def k_lsa_load(win_lo: fx.Int32, win_hi: fx.Int32, buf_lo: fx.Int32, buf_hi: fx.Int32,
                   slot_lo: fx.Int32, slot_hi: fx.Int32, chunk_lo: fx.Int32, chunk_hi: fx.Int32,
                   times_lo: fx.Int32, times_hi: fx.Int32, nranks: fx.Int32, rank: fx.Int32,
                   peer: fx.Int32, iters: fx.Int32):
        """Read the peer's source slot through its LSA pointer into this rank's destination
        slot, ``iters`` times; each CTA stamps its start and end."""
        bx, _, _ = fx.block_idx
        tx, _, _ = fx.thread_idx
        b, t = fx.Int32(bx), fx.Int32(tx)
        win = ops.recombine(win_lo, win_hi)
        buf = fx.Uint64(ops.recombine(buf_lo, buf_hi))
        slot = fx.Uint64(ops.recombine(slot_lo, slot_hi))
        chunk = fx.Uint64(ops.recombine(chunk_lo, chunk_hi))
        times = ops.recombine(times_lo, times_hi)
        off = chunk * _u64(b)
        src = fx.Uint64(ops.get_peer_pointer_team(win, off, nranks, rank, fx.Int32(1), peer))
        dst = buf + slot + off
        nvec = fx.Int32(fx.Uint32(chunk >> shift))
        if t == 0:
            _store_lsa_time(times, b, _clock())
        for i in fx.range(iters):
            # A system-scope acquire drops this GPU's cached copy of the peer's memory, so
            # every pass reads it over the fabric, as a reader of fresh peer data must.
            _llvm.fence(_llvm.AtomicOrdering.acquire)
            for e in fx.range(t, nvec, LSA_THREADS * unroll):
                copy_group(src, dst, e)
        fx.gpu.barrier()
        if t == 0:
            _store_lsa_time(times, b + LSA_MAX_BLOCKS, _clock())

    @flyc.jit
    def launch(a0: fx.Int32, a1: fx.Int32, a2: fx.Int32, a3: fx.Int32, a4: fx.Int32,
               a5: fx.Int32, a6: fx.Int32, a7: fx.Int32, a8: fx.Int32, a9: fx.Int32,
               nranks: fx.Int32, rank: fx.Int32, peer: fx.Int32, iters: fx.Int32,
               blocks: fx.Int32 = 1, stream: fx.Stream = fx.Stream(None)):
        k_lsa_load(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, nranks, rank, peer, iters).launch(
            grid=(blocks, 1, 1), block=(LSA_THREADS, 1, 1), stream=stream)

    return launch


_LOAD = {(vec, u): _make_load(vec, u) for vec in (8, 16) for u in (1, LOAD_UNROLL)}


# ---------------------------------------------------------------------------
# Host state
# ---------------------------------------------------------------------------

class PairPlacementError(RuntimeError):
    """The two ranks are not on two different hosts."""


class GinPath:
    """A device communicator pinned to one GIN backend, over the pair's window.

    Borrows GinRank's launches, which read ``dc``, ``net``, ``coop``, ``window``,
    ``out``, ``slot`` and ``received``.
    """

    handles, _common, _elapsed = GinRank.handles, GinRank._common, GinRank._elapsed
    pingpong, stream, read_signals = GinRank.pingpong, GinRank.stream, GinRank.read_signals

    def __init__(self, pair, gin_type):
        self.slot, self.window, self.out = pair.slot, pair.window, pair.out
        self.dev_comm = pair.comm.create_dev_comm(requirements=nccl.NCCLDevCommRequirements(
            gin_connection_type=nccl.NcclGinConnectionType.FULL,
            gin_context_count=1,
            gin_signal_count=NUM_SIGNALS,
            gin_counter_count=1,
            gin_type=gin_type,
        ))
        self.dc, nbytes = devcomm_to_device(self.dev_comm, pair.device)
        self.net = zeros(NET_BYTES, torch.uint8, pair.device)
        self.coop = zeros(COOP_BYTES, torch.uint8, pair.device)
        self.num_signals = NUM_SIGNALS
        self.received = [0] * NUM_SIGNALS
        self.probe = probe_devcomm(pair.out, self.dc, nbytes)
        got = (self.probe["rank"], self.probe["nranks"], self.probe["lsa_size"])
        if got != (pair.rank, 2, 2):
            raise RuntimeError(f"device communicator reads rank {got[0]}/{got[1]}, LSA {got[2]}; "
                               f"expected {pair.rank}/2, LSA 2")


class PairRank:
    """One GPU of the pair: the communicator, its window, and a GinPath per GIN path.

    The LSA paths borrow GinRank's flag kernels, which read ``window``, ``buf``,
    ``slot``, ``lsa_bases``, ``lsa_raised`` and ``lsa_times``.
    """

    src, dst, fill = GinRank.src, GinRank.dst, GinRank.fill
    calibrate_clock = GinRank.calibrate_clock
    _lsa, _lsa_elapsed = GinRank._lsa, GinRank._lsa_elapsed
    lsa_pingpong, lsa_stream = GinRank.lsa_pingpong, GinRank.lsa_stream

    def __init__(self, rank, uid, slot_bytes, paths, same_host):
        self.rank, self.nranks, self.peer, self.slot = rank, 2, 1 - rank, slot_bytes
        self.device = torch.device("cuda", rank % torch.cuda.device_count())
        torch.cuda.set_device(self.device)
        self.comm = nccl.Communicator.init(nranks=2, rank=rank, unique_id=uid)
        self.gin = {}
        self.window = None
        try:
            self.host_keys, self.hosts, self.gpus = self._exchange_host_ids()
            self._check_placement(paths, same_host)
            self.buf = nccl.torch.empty(2 * slot_bytes + FLAG_BYTES, dtype=torch.uint8,
                                        device=self.device)
            zero_(self.buf[2 * slot_bytes:])
            self.window = self.comm.register_window(self.buf)
            self.out = zeros(64, torch.int64, self.device)
            self.lsa_raised = {r: [0] * (2 * LSA_MAX_BLOCKS) for r in range(2)}
            self.lsa_bases = zeros(4 * LSA_MAX_BLOCKS, torch.int64, self.device)
            self.lsa_times = zeros(2 * LSA_MAX_BLOCKS, torch.int64, self.device)
            for path in paths:
                if path not in GIN_PATHS:
                    continue
                try:
                    self.gin[path] = GinPath(self, GIN_PATHS[path])
                except _nccl_bindings.NCCLError as e:
                    if e.status != _nccl_bindings.Result.InvalidUsage:
                        raise
                    # GIN connects here, not at init: one backend in RCCL_GIN_TYPE_LIST that
                    # cannot connect turns GIN off for every path.
                    hint = (": proxy needs a NIC in this GPU's PCI domain"
                            if "proxy" in paths else "")
                    raise GinUnavailable(f"rank {rank}: GIN did not connect for the {path} "
                                         f"device communicator ({e}){hint}") from e
            torch.cuda.synchronize()
        except BaseException:
            self.close()
            raise

    def _exchange_host_ids(self):
        """Both ranks' host ids and GPU indices, by a float sum allreduce: each rank fills its
        own half, as byte values (plus its device index), which floats hold exactly."""
        me = _local_host_id().encode()[:HOST_ID_BYTES]
        stride = HOST_ID_BYTES + 1
        ids = torch.zeros(2 * stride, dtype=torch.float32)
        base = self.rank * stride
        ids[base:base + len(me)] = torch.tensor(list(me), dtype=torch.float32)
        ids[base + HOST_ID_BYTES] = float(self.device.index)
        send = ids.to(self.device)
        recv = zeros(2 * stride, torch.float32, self.device)
        self.comm.allreduce(send, recv, nccl.NcclRedOp.SUM)
        torch.cuda.synchronize()
        got = recv.cpu().tolist()
        keys = [bytes(int(x) for x in got[r * stride:r * stride + HOST_ID_BYTES]).rstrip(b"\0")
                .decode() for r in range(2)]
        hosts = [k.split("\x1f", 1)[0] for k in keys]
        gpus = [int(got[r * stride + HOST_ID_BYTES]) for r in range(2)]
        return keys, hosts, gpus

    def _check_placement(self, paths, same_host):
        if self.host_keys[0] == self.host_keys[1] and not same_host:
            raise PairPlacementError(
                f"rank {self.rank}: both GPUs are on host {self.hosts[0]}; run one launcher per "
                "host, or pass --same-host to try the paths on one node")
        props = self.comm.properties
        if props.n_lsa_teams != 1:
            raise GinUnavailable(
                f"rank {self.rank}: hosts {self.hosts[0]} and {self.hosts[1]} are not in one "
                f"LSA team ({props.n_lsa_teams} teams): the GPUs are not in one vPOD, or the "
                "fabric is off (NCCL_MNNVL_ENABLE=0)")
        have = props.available_gin_types or frozenset()
        for path in paths:
            want = GIN_PATHS.get(path)
            if want is not None and (not props.device_api_support or want not in have):
                hint = (" (it needs RCCL_GIN_ANVIL_FABRIC_POD=1 RCCL_GIN_ANVIL_FABRIC_MEM=1, "
                        "and every other GIN path in --paths must connect too)"
                        if path == "sdma" else " (it needs a NIC in this GPU's PCI domain)")
                raise GinUnavailable(f"rank {self.rank}: {path} needs GIN {want.name}, the "
                                     f"communicator has {sorted(t.name for t in have)}{hint}")

    def load(self, nbytes, iters):
        """Read the peer's first ``nbytes`` of source into the destination; ticks for all
        ``iters`` reads, first CTA start to last CTA end."""
        vec, blocks = lsa_shape(nbytes)
        chunk = nbytes // blocks
        # Unrolled only when every thread gets whole groups.
        unroll = LOAD_UNROLL if (chunk // vec) % (LSA_THREADS * LOAD_UNROLL) == 0 else 1
        args = _halves(self.window.handle, self.buf.data_ptr(), self.slot, chunk,
                       self.lsa_times.data_ptr())
        _LOAD[vec, unroll](*args, fx.Int32(2), fx.Int32(self.rank), fx.Int32(self.peer),
                           fx.Int32(iters), blocks=blocks)
        torch.cuda.synchronize()
        return self._lsa_elapsed(blocks)

    def received_ok(self, nbytes):
        return torch.equal(on_host(self.dst[:nbytes]), pattern(self.peer, nbytes, self.device))

    def close(self):
        torch.cuda.synchronize()
        for g in self.gin.values():
            g.dev_comm.close()
        if self.window is not None:
            self.window.close()
        self.comm.destroy()


# ---------------------------------------------------------------------------
# Per-rank run
# ---------------------------------------------------------------------------

def rank_main(rank, nranks, uid, backend, barrier, sizes, paths, same_host, lat_budget,
              bw_budget):
    p = PairRank(rank, uid, max(sizes), paths, same_host)
    peer, initiator = p.peer, rank == 0
    hz = p.calibrate_clock()
    rows = {path: [] for path in paths}
    bad = {path: [] for path in paths}

    def one_way_load(nbytes, warmup, iters):
        # Only the initiator's reads are timed, with the peer idle, so the fabric carries one
        # direction as for the other paths. The peer then reads once, so both sides' data is
        # checked.
        ticks = None
        if initiator:
            p.load(nbytes, warmup)
            ticks = p.load(nbytes, iters)
        barrier.wait()
        if not initiator:
            p.load(nbytes, 1)
        return ticks

    def latency(path, nbytes, warmup, iters):
        if path == "store":
            return p.lsa_pingpong(peer, initiator, nbytes, warmup, iters)
        if path == "load":
            return one_way_load(nbytes, warmup, iters)
        return p.gin[path].pingpong(peer, initiator, nbytes, warmup, iters)

    def bandwidth(path, nbytes, iters):
        if path == "store":
            return p.lsa_stream(peer, initiator, nbytes, iters)
        if path == "load":
            return p.load(nbytes, iters) if initiator else None
        return p.gin[path].stream(peer, initiator, nbytes, iters)

    for path in paths:
        # Untimed pass: the first size otherwise pays one-time costs.
        p.fill(sizes[0])
        barrier.wait()
        latency(path, sizes[0], 0, 100)
        barrier.wait()
        for nbytes in sizes:
            p.fill(nbytes)
            iters = max(5, min(1000, lat_budget // nbytes))
            barrier.wait()
            # A ping-pong times round trips (two one-way trips each); a load is one trip.
            trips = iters if path == "load" else 2 * iters
            ticks = latency(path, nbytes, max(2, iters // 10), iters)
            if not p.received_ok(nbytes):
                bad[path].append(nbytes)
            barrier.wait()
            bw_iters = max(4, min(500, bw_budget // nbytes))
            bandwidth(path, nbytes, max(2, bw_iters // 10))     # warm-up
            zero_(p.dst[:nbytes])
            torch.cuda.synchronize()
            barrier.wait()
            bw_ticks = bandwidth(path, nbytes, bw_iters)
            barrier.wait()
            receiver = initiator if path == "load" else not initiator
            if receiver and not p.received_ok(nbytes) and nbytes not in bad[path]:
                bad[path].append(nbytes)
            if initiator:
                rows[path].append(dict(bytes=nbytes, lat_us=ticks / hz / trips * 1e6,
                                       bw_gbs=bw_iters * nbytes / (bw_ticks / hz) / 1e9))
    signals_ok = {path: g.read_signals() == g.received for path, g in p.gin.items()}
    info = dict(hosts=p.hosts, gpus=p.gpus,
                gin_types=sorted(t.name for t in (p.comm.properties.available_gin_types or ())),
                probe={path: g.probe for path, g in p.gin.items()})
    p.close()
    return dict(rows=rows, bad=bad, signals_ok=signals_ok, info=info, tick_hz=hz)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--paths", default="store,load,sdma",
                    help=f"comma-separated, from {','.join(PATHS)}")
    ap.add_argument("--sizes", default=",".join(str(s) for s in SIZES),
                    help="comma-separated byte sizes (multiples of 8)")
    ap.add_argument("--lat-budget", type=int, default=64 * MIB,
                    help="bytes per latency point; sets the iteration count")
    ap.add_argument("--bw-budget", type=int, default=1024 * MIB,
                    help="bytes per bandwidth point; sets the iteration count")
    ap.add_argument("--same-host", action="store_true",
                    help="run the pair on two GPUs of one node (no fabric, no vPOD)")
    ap.add_argument("--require", action="store_true",
                    help="fail, rather than skip, when the pair is not in one vPOD")
    ap.add_argument("--out", help="write the results as JSON (node 0 only)")
    ap.add_argument("--timeout", type=float, default=900.0)
    add_node_args(ap)
    args = ap.parse_args()

    paths = tuple(dict.fromkeys(args.paths.split(",")))
    sizes = [int(s) for s in args.sizes.split(",")]
    if set(paths) - set(PATHS) or not paths:
        print(f"--paths takes {', '.join(PATHS)}")
        return 1
    if any(s <= 0 or s % 8 for s in sizes):
        print("--sizes must be positive multiples of 8")
        return 1
    if args.nodes not in (1, 2):
        print("one rank per host: --nodes 2 (or 1 with --same-host)")
        return 1
    if args.nodes == 1 and not args.same_host:
        print("one launcher runs both ranks on this host; start one per host with --nodes 2, "
              "or pass --same-host")
        return 1
    if args.nodes == 1 and torch.cuda.device_count() < 2:
        print("--same-host needs 2 GPUs")
        return 1
    # Before any communicator, so every rank stops here and none waits on a peer.
    for path in paths:
        if path in GIN_PATHS:
            rccl_fly.check_gin_backend(GIN_PATHS[path])

    # Only the backends the paths use: a listed backend that cannot connect turns GIN off
    # for the whole communicator.
    env = {"RCCL_GIN_TYPE_LIST": ",".join(str(int(GIN_PATHS[p])) for p in paths
                                          if p in GIN_PATHS)}
    if args.nodes > 1:
        env.update({k: v for k, v in POD_OPT_INS.items() if k not in os.environ})
    if not env["RCCL_GIN_TYPE_LIST"]:
        del env["RCCL_GIN_TYPE_LIST"]
    print(f"===== vPOD pair: paths {', '.join(paths)}"
          f"{' (on one host)' if args.same_host else ''} =====", flush=True)
    res = run_ranks(rank_main, 2, None, timeout=args.timeout, env=env, sizes=sizes, paths=paths,
                    same_host=args.same_host, lat_budget=args.lat_budget,
                    bw_budget=args.bw_budget, **node_kwargs(args))

    statuses = {s for s, _ in res.values()}
    if statuses == {"unavailable"} and not args.require:
        print(f"SKIP: {next(iter(res.values()))[1]}")
        return 0
    rc = 0
    for rank in sorted(res):
        status, result = res[rank]
        if status != "ok":
            print(f"[rank {rank}] {status.upper()}\n{result}")
            rc = 1
            continue
        for path in paths:
            if result["bad"][path]:
                print(f"[rank {rank}] FAIL {path}: wrong data at sizes {result['bad'][path]}")
                rc = 1
        for path, ok in result["signals_ok"].items():
            if not ok:
                print(f"[rank {rank}] FAIL {path}: signal counters disagree with the host")
                rc = 1
    if rc:
        return rc
    if 0 not in res:
        print("PASS: vPOD pair (node 0 prints the results)")
        return 0

    r0 = res[0][1]
    info = r0["info"]
    print(f"rank 0 on {info['hosts'][0]} (gpu {info['gpus'][0]}), "
          f"rank 1 on {info['hosts'][1]} (gpu {info['gpus'][1]}): one LSA team, "
          f"GIN {', '.join(info['gin_types']) or 'none'}; clock {r0['tick_hz'] / 1e6:.2f} MHz")
    head = (["size"] + [f"{p} one-way (us)" for p in paths] + [f"{p} (GB/s)" for p in paths])
    print("\n| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for i, nbytes in enumerate(sizes):
        cells = [human(nbytes)]
        cells += [f"{r0['rows'][p][i]['lat_us']:.2f}" for p in paths]
        cells += [f"{r0['rows'][p][i]['bw_gbs']:.2f}" for p in paths]
        print("| " + " | ".join(cells) + " |")
    print("\nPASS: vPOD pair")
    if args.out and args.node_rank == 0:
        with open(args.out, "w") as f:
            json.dump(dict(meta=run_meta(), results=r0), f, indent=1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
