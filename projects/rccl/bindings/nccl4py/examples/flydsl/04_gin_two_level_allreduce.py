#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Two-level fp32 allreduce with a different GIN backend at each level.

Ranks are H hosts of L ranks each; world rank ``h * L + l``. Two communicators:

* the world communicator, whose device communicator requires GIN proxy
  (``--cross proxy``; Anvil SDMA does not reach across hosts), or Anvil SDMA
  on an MI450 fabric pod (``--cross sdma``; needs
  ``RCCL_GIN_ANVIL_FABRIC_POD=1 RCCL_GIN_ANVIL_FABRIC_MEM=1``);
* a per-host split (``color=h``), whose device communicator requires Anvil
  SDMA.

Each rank owns chunk ``l`` of the vector. One kernel runs one or more
allreduces back to back; every CTA runs each of them on its own slice of the
chunk, with its own signals and flags:

0. entry: an LSA flag barrier among the local ranks, so no rank reads a
   peer's input, or overwrites its output, before the peer is ready;
1. reduce-scatter inside the host: load chunk ``l`` of every local rank's
   input over LSA and sum it on the CUs;
2. exchange that partial with rank ``l`` of every other host (put + signal
   on the world device communicator) and sum the H partials in host order,
   so every host gets the same bits;
3. share the final chunk with the other local ranks, either with Anvil SDMA
   put + signal on the per-host device communicator (``--share sdma``) or
   with LSA stores and flags (``--share lsa``).

Checks, per share mode: the result against an exact reference (inputs are
small integers, so fp32 sums are exact), on the host after the launch and
in the kernel after every iteration; launches skewed by rank; several
iterations per launch; controls that must fail (one corrupted input element;
one corrupted output element); a soak; and every signal counter against
what the host expects. ``--bench`` times each stage for both share modes.

Two hosts on one 8-GPU node (``--fake-hosts 2`` sets NCCL_HOSTID per rank, so
the world communicator crosses "hosts" over the NIC):

    python 04_gin_two_level_allreduce.py --nranks 8 --fake-hosts 2

Real nodes, one launcher per node, the same arguments on each:

    python 04_gin_two_level_allreduce.py --nranks 16 --nodes 2 --node-rank $N \\
        --rendezvous node0:29500

Set GIN_HOST_OPS=1 on GPUs that torch has no kernels for (see gin_harness).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm

import nccl.core as nccl
from nccl.bindings import nccl as _nccl_bindings
from nccl.core.device import flydsl as rccl_fly

from gin_harness import (BACKENDS, COOP_BYTES, MAX_BLOCKS, MO_ACQUIRE, MO_RELAXED, NET_BYTES,
                         GinRank, GinUnavailable, _clock, _halves, _launch_probe, _load_u64,
                         _put, _read_flag, _setup, _store_lsa_time, _u64, _wait, _write_flag,
                         add_node_args, node_kwargs, on_host, ops, run_ranks, work_device,
                         zero_, zeros)

KIB, MIB = 1 << 10, 1 << 20
THREADS = 256
VEC = 16                        # bytes per vector: 4 floats
BLOCK_BYTES = 64 * KIB          # one CTA per this much of a chunk, up to MAX_BLOCKS
MAX_LOCAL = 8
MAX_HOSTS = 18                  # the fabric pod cap of 72 ranks at 4 per host
FLAG_SET = MAX_BLOCKS * MAX_LOCAL * 8          # one flag per CTA and source rank
FLAG_BYTES = 2 * FLAG_SET                       # stage 3 flags, then entry flags
# One signal (or LSA flag) per CTA and source rank, so a peer already on the
# next launch cannot stand in for one still on this launch.
WORLD_SIGNALS = MAX_BLOCKS * MAX_HOSTS
HOST_SIGNALS = MAX_BLOCKS * MAX_LOCAL
SIZES = [4 * KIB, 64 * KIB, MIB, 16 * MIB, 64 * MIB]
SKEW_TICKS = 200_000            # per step; 2 ms at the 100 MHz counter
BENCH_WARM = 20                 # untimed iterations that absorb launch skew
PIPELINED = 8                   # iterations per launch in the pipelined checks
PERIOD = 17                     # every rank's input repeats with this period
PROXY = nccl.NcclGinType(BACKENDS["proxy"])
SDMA = nccl.NcclGinType(BACKENDS["sdma"])
SHARES = ("sdma", "lsa")
CROSS = {"proxy": PROXY, "sdma": SDMA}

# Device-resident state, int64, advanced by the kernel (no host round trip).
# Per CTA, iterations so far, which is the count each source's signal or flag
# has to reach: XBASE stage 2, SBASE stage 3 over SDMA, EPOCH stage 3 over
# LSA, ENTRY the entry barrier. WRONG: elements the in-kernel check got wrong.
XBASE, SBASE, EPOCH, ENTRY, WRONG = (i * MAX_BLOCKS for i in range(5))
STATE_LEN = WRONG + 1
# Per-CTA accumulated ticks: entry barrier, stage 1, stage 2, stage 3, whole
# iteration.
NTIMES = 5
# Kernel parameter block, int64 each. The host window is
# [input | output | LSA flags], with the output and flags at fixed offsets.
(P_WDC, P_WNET, P_HDC, P_HNET, P_COOP, P_HWIN, P_WWIN, P_HBUF, P_WBUF, P_TIMES,
 P_STATE, P_OUT, P_FLAGS, P_REF, NPARAMS) = range(15)


def _f32_ptr(addr):
    return fx.inttoptr(fx.PointerType.get(fx.Float32.ir_type, fx.AddressSpace.Global, VEC),
                       fx.Uint64(addr))


def _load_vec(addr):
    return fx.generic_load(_f32_ptr(addr), dtype=fx.Float32, count=VEC // 4)


def _store_vec(addr, v):
    fx.generic_store(_f32_ptr(addr), v)


def _publish():
    # Every thread releases its stores (system scope: the NIC and the SDMA
    # engine read them) before thread 0 hands them to GIN or raises a flag.
    _llvm.fence(_llvm.AtomicOrdering.release)
    fx.gpu.barrier()


def _make_kernel(L, H, share):
    """One kernel per (ranks per host, hosts, share mode): the peer loops unroll."""
    sdma = share == "sdma"

    @flyc.kernel
    def k_two_level(p_lo: fx.Int32, p_hi: fx.Int32, chunk_vecs: fx.Int32, sub_vecs: fx.Int32,
                    h: fx.Int32, l: fx.Int32, it0: fx.Int32, skew_lo: fx.Int32,
                    skew_hi: fx.Int32, iters: fx.Int32, warm: fx.Int32, verify: fx.Int32):
        """``iters`` allreduces, the first being iteration ``it0`` of the run.

        Iteration i reduces the inputs scaled by ``i % 3 + 1``, so data from
        another iteration does not pass for this one. With ``verify``, every
        iteration's output is compared with the reference in the kernel.
        Stage times add up from iteration ``warm`` of this launch on.
        """
        bx, _, _ = fx.block_idx
        tx, _, _ = fx.thread_idx
        b, t = fx.Int32(bx), fx.Int32(tx)
        p = ops.recombine(p_lo, p_hi)
        wdc, hdc = _load_u64(p, P_WDC), _load_u64(p, P_HDC)
        wnet = _load_u64(p, P_WNET) + _u64(b) * NET_BYTES
        hnet = _load_u64(p, P_HNET) + _u64(b) * NET_BYTES
        coop = _load_u64(p, P_COOP) + _u64(b) * COOP_BYTES
        hwin, wwin = _load_u64(p, P_HWIN), _load_u64(p, P_WWIN)
        hbuf, wbuf = _load_u64(p, P_HBUF), _load_u64(p, P_WBUF)
        times, state = _load_u64(p, P_TIMES), _load_u64(p, P_STATE)
        out_off, flags = _load_u64(p, P_OUT), _load_u64(p, P_FLAGS)
        ref = _load_u64(p, P_REF)
        skew = fx.Uint64(ops.recombine(skew_lo, skew_hi))
        if t == 0:
            ops.coop_init_thread(coop)
            ops.gin_init(wnet, ops.gin_backend_mask_all(), wdc, fx.Int32(0))
            ops.gin_init(hnet, ops.gin_backend_mask_all(), hdc, fx.Int32(0))

        chunk = _u64(chunk_vecs) * VEC
        sub = _u64(sub_vecs) * VEC
        # CTA b's slice of chunk l; the world window holds the partials,
        # [parity][host], one chunk each.
        mine = chunk * _u64(l) + sub * _u64(b)
        final = out_off + mine          # the same offset in every local rank's output

        def lsa_ptr(offset, peer):
            return fx.Uint64(ops.get_peer_pointer_team(hwin, offset, fx.Int32(L), l,
                                                       fx.Int32(1), peer))

        ins = [lsa_ptr(mine, fx.Int32(q)) for q in range(L)]
        outs = [lsa_ptr(final, (l + k) % L) for k in range(1, L)]
        my_flags = flags + _u64(b) * (MAX_LOCAL * 8)
        entry_flags = my_flags + FLAG_SET
        wrong = fx.inttoptr(fx.PointerType.get(fx.Int64.ir_type, fx.AddressSpace.Global, 8),
                            state + WRONG * 8)

        s0 = _clock()
        c = s0
        while (c - s0) < skew:
            c = _clock()

        # Partials alternate between two buffers: rank l of another host is at
        # most one iteration ahead, since it needs this rank's partial for each.
        for it in fx.range(fx.Int32(0), iters):
            ta = _clock()
            step = it0 + it
            base = (_u64(step) % 2) * H * chunk + sub * _u64(b)
            scale = ((step % 3) + 1).to(fx.Float32)

            # Entry: every local rank has its input ready and is done with
            # its previous output, which this iteration's stage 3 overwrites.
            if t == 0:
                entry = _load_u64(state, ENTRY + b) + 1
                for k in fx.range_constexpr(1, L):
                    _write_flag(lsa_ptr(entry_flags + _u64(l) * 8, (l + k) % L), entry)
                for k in fx.range_constexpr(1, L):
                    fe = hbuf + entry_flags + _u64((l + k) % L) * 8
                    seen_e = _read_flag(fe)
                    while seen_e < entry:
                        seen_e = _read_flag(fe)
                _store_lsa_time(state, ENTRY + b, entry)
            fx.gpu.barrier()
            _llvm.fence(_llvm.AtomicOrdering.acquire)
            te = _clock()

            # Stage 1: sum chunk l of every local input into partial[.][h].
            my_partial = base + _u64(h) * chunk
            for e1 in fx.range(t, sub_vecs, THREADS):
                off1 = _u64(e1) * VEC
                acc1 = _load_vec(ins[0] + off1)
                for q in fx.range_constexpr(1, L):
                    acc1 = acc1 + _load_vec(ins[q] + off1)
                _store_vec(wbuf + my_partial + off1, acc1 * scale)
            _publish()
            tb = _clock()

            # Stage 2: partial to rank l of every other host; wait for theirs.
            if t == 0:
                wteam = (fx.Int32(H * L), h * L + l, fx.Int32(1))
                xbase = _load_u64(state, XBASE + b) + 1
                for k in fx.range_constexpr(1, H):
                    peer = ((h + k) % H) * L + l
                    _put(wnet, wteam, peer, wwin, my_partial, my_partial, sub,
                         b * MAX_HOSTS + h, coop)
                for k in fx.range_constexpr(1, H):
                    _wait(wnet, coop, b * MAX_HOSTS + (h + k) % H, xbase)
                _store_lsa_time(state, XBASE + b, xbase)
            fx.gpu.barrier()
            _llvm.fence(_llvm.AtomicOrdering.acquire)
            for e2 in fx.range(t, sub_vecs, THREADS):
                off2 = _u64(e2) * VEC
                acc2 = _load_vec(wbuf + base + off2)
                for hh in fx.range_constexpr(1, H):
                    acc2 = acc2 + _load_vec(wbuf + base + chunk * hh + off2)
                _store_vec(hbuf + final + off2, acc2)
            _publish()
            tc = _clock()

            # Stage 3: final chunk to every other local rank.
            if fx.const_expr(sdma):
                if t == 0:
                    hteam = (fx.Int32(L), l, fx.Int32(1))
                    sbase = _load_u64(state, SBASE + b) + 1
                    for k in fx.range_constexpr(1, L):
                        _put(hnet, hteam, (l + k) % L, hwin, final, final, sub,
                             b * MAX_LOCAL + l, coop)
                    for k in fx.range_constexpr(1, L):
                        _wait(hnet, coop, b * MAX_LOCAL + (l + k) % L, sbase)
                    _store_lsa_time(state, SBASE + b, sbase)
                    ops.gin_flush(hnet, coop, fx.Int32(MO_ACQUIRE))
                    ops.gin_flush(wnet, coop, fx.Int32(MO_ACQUIRE))
            else:
                for e3 in fx.range(t, sub_vecs, THREADS):
                    off3 = _u64(e3) * VEC
                    v3 = _load_vec(hbuf + final + off3)
                    for q in fx.range_constexpr(L - 1):
                        _store_vec(outs[q] + off3, v3)
                _publish()
                if t == 0:
                    epoch = _load_u64(state, EPOCH + b) + 1
                    for k in fx.range_constexpr(1, L):
                        _write_flag(lsa_ptr(my_flags + _u64(l) * 8, (l + k) % L), epoch)
                    for k in fx.range_constexpr(1, L):
                        f = hbuf + my_flags + _u64((l + k) % L) * 8
                        seen = _read_flag(f)
                        while seen < epoch:
                            seen = _read_flag(f)
                    _store_lsa_time(state, EPOCH + b, epoch)
                    ops.gin_flush(wnet, coop, fx.Int32(MO_ACQUIRE))
            fx.gpu.barrier()
            td = _clock()
            if verify != 0:
                # This CTA waited for its slice of every chunk; nobody writes
                # them again before this rank passes the next entry.
                _llvm.fence(_llvm.AtomicOrdering.acquire)
                for q in fx.range_constexpr(L):
                    q_off = chunk * q + sub * _u64(b)
                    for e4 in fx.range(t, sub_vecs * (VEC // 4), THREADS):
                        o4 = q_off + _u64(e4) * 4
                        got = fx.generic_load(ops.as_global_ptr(hbuf + out_off + o4,
                                                                fx.Float32.ir_type),
                                              dtype=fx.Float32)
                        want = fx.generic_load(ops.as_global_ptr(ref + o4, fx.Float32.ir_type),
                                               dtype=fx.Float32) * scale
                        if got != want:
                            fx.atomic_add(wrong, fx.Int64(1))
                fx.gpu.barrier()
            if t == 0:
                if it >= warm:
                    spans = (te - ta, tb - te, tc - tb, td - tc, td - ta)
                    for i in fx.range_constexpr(NTIMES):
                        idx = b * NTIMES + i
                        _store_lsa_time(times, idx, _load_u64(times, idx) + spans[i])

    @flyc.jit
    def launch(a0: fx.Int32, a1: fx.Int32, chunk_vecs: fx.Int32, sub_vecs: fx.Int32,
               h: fx.Int32, l: fx.Int32, it0: fx.Int32, s0: fx.Int32, s1: fx.Int32,
               iters: fx.Int32, warm: fx.Int32, verify: fx.Int32,
               blocks: fx.Int32 = 1, stream: fx.Stream = fx.Stream(None)):
        k_two_level(a0, a1, chunk_vecs, sub_vecs, h, l, it0, s0, s1, iters, warm,
                    verify).launch(grid=(blocks, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


@flyc.kernel
def k_read_signals(dc_lo: fx.Int32, dc_hi: fx.Int32, net_lo: fx.Int32, net_hi: fx.Int32,
                   coop_lo: fx.Int32, coop_hi: fx.Int32, out_lo: fx.Int32, out_hi: fx.Int32,
                   n: fx.Int32):
    _, net, _ = _setup(dc_lo, dc_hi, net_lo, net_hi, coop_lo, coop_hi)
    out = ops.recombine(out_lo, out_hi)
    for s in fx.range(fx.Int32(0), n):
        _store_lsa_time(out, s, ops.gin_read_signal(net, fx.Uint32(s), fx.Int32(64),
                                                    fx.Int32(MO_RELAXED)))


@flyc.jit
def _launch_read_signals(a0: fx.Int32, a1: fx.Int32, a2: fx.Int32, a3: fx.Int32, a4: fx.Int32,
                         a5: fx.Int32, a6: fx.Int32, a7: fx.Int32, n: fx.Int32,
                         stream: fx.Stream = fx.Stream(None)):
    k_read_signals(a0, a1, a2, a3, a4, a5, a6, a7, n).launch(
        grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


_KERNELS = {}


def _kernel(L, H, share):
    key = (L, H, share)
    if key not in _KERNELS:
        _KERNELS[key] = _make_kernel(L, H, share)
    return _KERNELS[key]


def blocks_for(chunk_bytes):
    """CTAs for a chunk: each CTA's slice must be a whole number of vectors."""
    nb = max(1, min(MAX_BLOCKS, chunk_bytes // BLOCK_BYTES))
    while chunk_bytes % (nb * VEC):
        nb //= 2
    return nb


def reference(nranks, n, device):
    """Sum over ranks of ``inputs(r)``, exact in fp32: one PERIOD summed, then tiled."""
    period = sum(inputs(r, PERIOD, device) for r in range(nranks))
    return period[torch.arange(n, device=device) % PERIOD]


def scale(step):
    """What iteration ``step`` of a run multiplies the inputs by."""
    return step % 3 + 1


def inputs(rank, n, device):
    i = torch.arange(n, dtype=torch.int64, device=device)
    return (((i * 7 + rank * 13) % PERIOD) - 8).to(torch.float32)


class TwoLevelRank:
    """World communicator (GIN proxy or SDMA) plus a per-host split (GIN Anvil SDMA)."""

    calibrate_clock = GinRank.calibrate_clock

    def __init__(self, rank, nranks, local, uid, max_bytes, barrier, cross="proxy",
                 say=lambda msg: None):
        if nranks % local or not 2 <= local <= MAX_LOCAL or nranks // local > MAX_HOSTS:
            raise ValueError(f"{nranks} ranks in hosts of {local}")
        cross_type = CROSS[cross]
        # Before any communicator, so every rank stops here and none waits on a peer.
        for gin_type in dict.fromkeys((cross_type, SDMA)):
            rccl_fly.check_gin_backend(gin_type)
        self.rank, self.nranks, self.local = rank, nranks, local
        self.hosts = nranks // local
        self.h, self.l = divmod(rank, local)
        self.max_bytes = max_bytes
        self.world_barrier = barrier
        self.device = torch.device("cuda", rank % torch.cuda.device_count())
        torch.cuda.set_device(self.device)
        self.world = nccl.Communicator.init(nranks=nranks, rank=rank, unique_id=uid)
        say("world communicator up")
        self.host = self.world.split(color=self.h, key=self.l)
        say("host communicator up")
        self.types = dict(world=sorted(t.name for t in self.world.properties.available_gin_types),
                          host=sorted(t.name for t in self.host.properties.available_gin_types))
        for comm, want, name in ((self.world, cross_type, "world"), (self.host, SDMA, "host")):
            if not comm.device_api_support or want not in comm.properties.available_gin_types:
                types = self.types[name]
                self.host.destroy()
                self.world.destroy()
                hint = (" (SDMA across hosts needs an MI450 fabric pod and"
                        " RCCL_GIN_ANVIL_FABRIC_POD=1 RCCL_GIN_ANVIL_FABRIC_MEM=1)"
                        if name == "world" and want == SDMA else "")
                raise GinUnavailable(f"rank {rank}: {name} communicator has GIN {types}, "
                                     f"needs {want.name}{hint}")

        chunk_max = max_bytes // local
        self.hbuf = nccl.torch.empty(2 * max_bytes + FLAG_BYTES, dtype=torch.uint8,
                                     device=self.device)
        zero_(self.hbuf)
        self.wbuf = nccl.torch.empty(2 * self.hosts * chunk_max, dtype=torch.uint8,
                                     device=self.device)
        self.hwin = self.host.register_window(self.hbuf)
        self.wwin = self.world.register_window(self.wbuf)
        say("windows registered")
        self.wdev = self.world.create_dev_comm(requirements=self._reqs(cross_type, WORLD_SIGNALS))
        say("world device communicator up")
        self.hdev = self.host.create_dev_comm(requirements=self._reqs(SDMA, HOST_SIGNALS))
        say("host device communicator up")

        nbytes = _nccl_bindings.dev_comm_dtype.itemsize
        self.wdc = self._device_copy(self.wdev, nbytes)
        self.hdc = self._device_copy(self.hdev, nbytes)
        self.wnet = zeros(MAX_BLOCKS * NET_BYTES, torch.uint8, self.device)
        self.hnet = zeros(MAX_BLOCKS * NET_BYTES, torch.uint8, self.device)
        self.coop = zeros(MAX_BLOCKS * COOP_BYTES, torch.uint8, self.device)
        self.times = zeros(MAX_BLOCKS * NTIMES, torch.int64, self.device)
        self.state = zeros(STATE_LEN, torch.int64, self.device)
        self.ref = zeros(max_bytes // 4, torch.float32, self.device)
        self.out = zeros(max(WORLD_SIGNALS, HOST_SIGNALS, 64), torch.int64, self.device)
        self.filled = None
        params = [0] * NPARAMS
        params[P_WDC], params[P_WNET] = self.wdc.data_ptr(), self.wnet.data_ptr()
        params[P_HDC], params[P_HNET] = self.hdc.data_ptr(), self.hnet.data_ptr()
        params[P_COOP] = self.coop.data_ptr()
        params[P_HWIN], params[P_WWIN] = self.hwin.handle, self.wwin.handle
        params[P_HBUF], params[P_WBUF] = self.hbuf.data_ptr(), self.wbuf.data_ptr()
        params[P_TIMES], params[P_STATE] = self.times.data_ptr(), self.state.data_ptr()
        params[P_OUT], params[P_FLAGS] = max_bytes, 2 * max_bytes
        params[P_REF] = self.ref.data_ptr()
        self.params = torch.tensor([ctypes.c_int64(v).value for v in params], dtype=torch.int64,
                                   device=self.device)
        # What the host expects each devcomm's signals to read.
        self.expect = dict(world=[0] * WORLD_SIGNALS, host=[0] * HOST_SIGNALS)
        self.iterations = 0
        self.tick_hz = None
        torch.cuda.synchronize()
        self.probe = dict(world=self._probe(self.wdc, nbytes), host=self._probe(self.hdc, nbytes))
        self._check_layout()

    @staticmethod
    def _reqs(gin_type, signals):
        return nccl.NCCLDevCommRequirements(
            gin_connection_type=nccl.NcclGinConnectionType.FULL,
            gin_context_count=1,
            gin_signal_count=signals,
            gin_counter_count=1,
            gin_type=gin_type,
        )

    def _device_copy(self, dev_comm, nbytes):
        host = bytearray(ctypes.string_at(dev_comm.ptr, nbytes))
        return torch.frombuffer(host, dtype=torch.uint8).to(self.device)

    def _probe(self, dc, host_devcomm_bytes):
        _launch_probe(*_halves(self.out.data_ptr(), dc.data_ptr()))
        torch.cuda.synchronize()
        gin_bytes, devcomm_bytes, rank, nranks, lsa_size, _, _ = self.out[:7].tolist()
        if gin_bytes > NET_BYTES:
            raise RuntimeError(f"ncclGin_C is {gin_bytes} B; raise NET_BYTES ({NET_BYTES})")
        if devcomm_bytes > host_devcomm_bytes:
            raise RuntimeError(f"nccl4py's ncclDevComm is {host_devcomm_bytes} B but RCCL's is "
                               f"{devcomm_bytes} B; the device copy would be truncated")
        return dict(rank=rank, nranks=nranks, lsa_size=lsa_size)

    def _check_layout(self):
        """Ranks as expected; world LSA whole hosts, and one host when NCCL_HOSTID splits it."""
        split = bool(os.environ.get("NCCL_HOSTID"))
        for name, rank, nranks in (("world", self.rank, self.nranks),
                                   ("host", self.l, self.local)):
            got = self.probe[name]
            lsa = got["lsa_size"]
            if name == "host" or split:
                lsa_ok, want = lsa == self.local, f"{self.local}"
            else:
                lsa_ok, want = lsa > 0 and lsa % self.local == 0, f"whole hosts of {self.local}"
            if (got["rank"], got["nranks"]) != (rank, nranks) or not lsa_ok:
                raise RuntimeError(f"{name} devcomm reads rank {got['rank']}/{got['nranks']} "
                                   f"LSA {lsa}, expected {rank}/{nranks} and LSA {want}")

    # -- host steps ---------------------------------------------------------

    def barrier(self):
        """Every rank of every node, once this rank's GPU work is done."""
        torch.cuda.synchronize()
        self.world_barrier.wait()

    def shape(self, nbytes):
        chunk = nbytes // self.local
        if nbytes % (self.local * VEC) or nbytes > self.max_bytes:
            raise ValueError(f"{nbytes} B does not fit {self.local} chunks of whole vectors")
        nb = blocks_for(chunk)
        return chunk // VEC, chunk // VEC // nb, nb

    def prepare(self, nbytes):
        n = nbytes // 4
        if self.filled != nbytes:
            work = work_device(self.device)
            self.inputs = inputs(self.rank, n, work)
            self.ref[:n].copy_(reference(self.nranks, n, work))
            self.filled = nbytes
        self.hbuf[:nbytes].view(torch.float32).copy_(self.inputs)
        zero_(self.hbuf[self.max_bytes:self.max_bytes + nbytes])
        zero_(self.state[WRONG:WRONG + 1])

    def launch(self, nbytes, share, skew=0, iters=1, warm=0, verify=False):
        chunk_vecs, sub_vecs, nb = self.shape(nbytes)
        fn = _kernel(self.local, self.hosts, share)
        fn(*_halves(self.params.data_ptr()), fx.Int32(chunk_vecs), fx.Int32(sub_vecs),
           fx.Int32(self.h), fx.Int32(self.l), fx.Int32(self.iterations), *_halves(skew),
           fx.Int32(iters), fx.Int32(warm), fx.Int32(int(verify)), blocks=nb)
        self.iterations += iters
        for b in range(nb):
            for hs in range(self.hosts):
                if hs != self.h:
                    self.expect["world"][b * MAX_HOSTS + hs] += iters
            for ls in range(self.local):
                if share == "sdma" and ls != self.l:
                    self.expect["host"][b * MAX_LOCAL + ls] += iters
        return nb

    def output(self, nbytes):
        return self.hbuf[self.max_bytes:self.max_bytes + nbytes].view(torch.float32)

    def mismatches(self, nbytes):
        """Wrong elements in the last iteration's output."""
        want = on_host(self.ref[:nbytes // 4]) * scale(self.iterations - 1)
        return int((on_host(self.output(nbytes)) != want).sum())

    def wrong_in_kernel(self):
        """Wrong elements the in-kernel check saw, over every verified iteration."""
        return int(self.state[WRONG])

    def read_signals(self):
        got = {}
        for name, dc, net, n in (("world", self.wdc, self.wnet, WORLD_SIGNALS),
                                 ("host", self.hdc, self.hnet, HOST_SIGNALS)):
            _launch_read_signals(*_halves(dc.data_ptr(), net.data_ptr(), self.coop.data_ptr(),
                                          self.out.data_ptr()), fx.Int32(n))
            torch.cuda.synchronize()
            got[name] = self.out[:n].tolist()
        return got

    def stage_us(self, nb, iters):
        """Per stage, the slowest CTA's mean over ``iters`` iterations, in us."""
        t = on_host(self.times).view(MAX_BLOCKS, NTIMES)[:nb].max(dim=0).values.tolist()
        return [v / iters / self.tick_hz * 1e6 for v in t]

    def close(self):
        torch.cuda.synchronize()
        self.hdev.close()
        self.wdev.close()
        self.hwin.close()
        self.wwin.close()
        self.host.destroy()
        self.world.destroy()


def rank_main(rank, nranks, uid, backend, barrier, local, cross, sizes, shares, soak_rounds,
              bench_iters, verbose):
    def say(msg):
        if verbose:
            print(f"[rank {rank} {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)

    say("init")
    g = TwoLevelRank(rank, nranks, local, uid, max(sizes), barrier, cross, say)
    failures = []

    def expect(name, ok):
        if not ok:
            failures.append(f"rank {rank}: {name}")

    def run(nbytes, share, skew=0, iters=1, corrupt_input=False):
        """(wrong elements in the final output, wrong elements over all iterations).

        With ``corrupt_input``, rank 0 adds 1 to the last element of its input
        after the reference is taken. That element is in the last chunk, so it
        goes through all three stages before it reaches every rank's output.
        """
        g.prepare(nbytes)
        if corrupt_input and rank == 0:
            last = g.hbuf[:nbytes].view(torch.float32)[-1:]
            last.copy_(last.cpu() + 1)
        g.barrier()
        g.launch(nbytes, share, skew, iters=iters, verify=True)
        g.barrier()
        return g.mismatches(nbytes), g.wrong_in_kernel()

    def check(name, wrong):
        final, every = wrong
        expect(f"{name}: {final} wrong elements at the end, {every} over all iterations",
               final == 0 and every == 0)

    info = dict(host=g.h, local_rank=g.l, gin_types=g.types, probe=g.probe)
    say(f"ready: {json.dumps(info)}")
    skew = (nranks - 1 - rank) * SKEW_TICKS
    for nbytes in sizes:
        for share in shares:
            say(f"{share} {nbytes} B")
            check(f"{share} {nbytes} B", run(nbytes, share))
            check(f"{share} {nbytes} B skewed", run(nbytes, share, skew=skew))
            # Several iterations per launch: no host barrier between them.
            check(f"{share} {nbytes} B pipelined", run(nbytes, share, skew=skew,
                                                       iters=PIPELINED))

    # Controls: the checks must catch one wrong input element on every rank,
    # once per iteration in the kernel, and a single corrupted output element.
    say("controls")
    nbytes = max(sizes)
    for share in shares:
        final, every = run(nbytes, share, iters=PIPELINED, corrupt_input=True)
        expect(f"control {share}: one corrupted input element counted as {final} at the end "
               f"and {every} in the kernel over {PIPELINED} iterations",
               final == 1 and every == PIPELINED)
    final, _ = run(nbytes, shares[0])
    elem = g.output(nbytes)[(rank * 131) % (nbytes // 4):][:1]
    elem.copy_(elem.cpu() + 1)
    expect(f"control: one corrupted element counted as {g.mismatches(nbytes) - final}",
           g.mismatches(nbytes) == final + 1)

    say("soak")
    t0 = time.monotonic()
    for i in range(soak_rounds):
        nbytes = sizes[i % len(sizes)]
        share = shares[(i // len(sizes)) % len(shares)]
        iters = 1 + i % PIPELINED
        check(f"soak round {i} {share} {nbytes} B x{iters}", run(nbytes, share, iters=iters))
    soak_s = time.monotonic() - t0

    # All iterations in one launch, so ranks do not time each other's launch skew.
    bench = {}
    if bench_iters:
        say("bench")
        g.calibrate_clock()
        for nbytes in sizes:
            for share in shares:
                g.prepare(nbytes)
                g.barrier()
                zero_(g.times)
                nb = g.launch(nbytes, share, iters=BENCH_WARM + bench_iters, warm=BENCH_WARM)
                g.barrier()
                bad = g.mismatches(nbytes)
                expect(f"bench {share} {nbytes} B: {bad} wrong elements", bad == 0)
                entry, rs, xh, sh, total = g.stage_us(nb, bench_iters)
                bench[f"{share}/{nbytes}"] = dict(
                    share=share, bytes=nbytes, ctas=nb, entry_us=entry, reduce_scatter_us=rs,
                    cross_host_us=xh, share_us=sh, iteration_us=total,
                    algbw_gbps=nbytes / total / 1e3)

    g.barrier()
    signals = g.read_signals()
    for name in ("world", "host"):
        expect(f"{name} signal counters differ from the host's count",
               signals[name] == g.expect[name])
    g.barrier()
    g.close()
    return dict(failures=failures, info=info, soak_rounds=soak_rounds, soak_s=soak_s,
                bench=bench)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nranks", type=int, default=min(8, torch.cuda.device_count()),
                    help="world size over all nodes")
    ap.add_argument("--local", type=int, default=None,
                    help="ranks per host (default: nranks / fake-hosts / nodes)")
    ap.add_argument("--fake-hosts", type=int, default=1,
                    help="split each node into this many hosts by setting NCCL_HOSTID per rank")
    add_node_args(ap)
    ap.add_argument("--cross", choices=sorted(CROSS), default="proxy",
                    help="GIN backend of stage 2, across hosts (sdma: MI450 fabric pod only)")
    ap.add_argument("--share", default=",".join(SHARES), help="stage 3 modes: sdma,lsa")
    ap.add_argument("--sizes", default=",".join(str(s) for s in SIZES), help="bytes")
    ap.add_argument("--soak-rounds", type=int, default=200)
    ap.add_argument("--bench", type=int, default=0, metavar="ITERS",
                    help="time each stage over ITERS back-to-back iterations in one launch "
                         "per size and mode")
    ap.add_argument("--out", default=None,
                    help="write rank 0's results here as JSON (node 0 only)")
    ap.add_argument("--require", action="store_true",
                    help="fail, rather than skip, when a backend does not come up")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--verbose", action="store_true", help="print each rank's progress")
    args = ap.parse_args()

    per_node = args.nranks // args.nodes
    local = args.local or per_node // args.fake_hosts
    # Signal ids are laid out per CTA for MAX_HOSTS hosts and MAX_LOCAL ranks.
    if (not 2 <= local <= MAX_LOCAL or per_node % local
            or not 2 <= args.nranks // local <= MAX_HOSTS):
        print(f"needs 2 to {MAX_HOSTS} hosts of 2 to {MAX_LOCAL} ranks; got {args.nranks} ranks, "
              f"{local} per host")
        return 1
    shares = tuple(args.share.split(","))
    sizes = [int(s) for s in args.sizes.split(",")]

    def rank_env(r):
        if args.fake_hosts == 1:
            return {}
        return {"NCCL_HOSTID": f"two-level-host-{r // local}"}

    # List only the backends this run uses: --cross and SDMA. If a listed backend
    # cannot connect (proxy on a node whose NICs cannot reach the GPUs), RCCL turns
    # GIN off for the whole communicator. Each devcomm pins the one it uses.
    gin_types = dict.fromkeys((CROSS[args.cross], SDMA))
    env = {"RCCL_GIN_TYPE_LIST": ",".join(str(int(t)) for t in gin_types)}
    print(f"===== two-level allreduce: {args.nranks} ranks, {args.nranks // local} hosts of "
          f"{local}, stage 2 over {args.cross}, stage 3 over {', '.join(shares)} =====", flush=True)
    res = run_ranks(rank_main, args.nranks, None, timeout=args.timeout, env=env,
                    rank_env=rank_env, local=local, cross=args.cross, sizes=sizes, shares=shares,
                    soak_rounds=args.soak_rounds, bench_iters=args.bench, verbose=args.verbose,
                    **node_kwargs(args))
    statuses = {s for s, _ in res.values()}
    if statuses == {"unavailable"} and not args.require:
        print(f"SKIP: {next(iter(res.values()))[1]}")
        return 0
    bad = False
    for rank in sorted(res):
        status, result = res[rank]
        if status != "ok":
            bad = True
            print(f"[rank {rank}] {status.upper()}\n{result}")
            continue
        if rank == min(res):
            print(f"[rank {rank}] {json.dumps(result['info'])}")
            print(f"soak: {result['soak_rounds']} rounds in {result['soak_s']:.1f} s")
            if result["bench"]:
                print("per iteration, slowest CTA, mean over --bench iterations:")
                print(f"{'share':>5} {'bytes':>10} {'CTAs':>4} {'entry us':>9} {'RS us':>8} "
                      f"{'x-host us':>10} {'share us':>9} {'total us':>9} {'algbw GB/s':>11}")
                for r in result["bench"].values():
                    print(f"{r['share']:>5} {r['bytes']:>10} {r['ctas']:>4} {r['entry_us']:>9.1f} "
                          f"{r['reduce_scatter_us']:>8.1f} {r['cross_host_us']:>10.1f} "
                          f"{r['share_us']:>9.1f} {r['iteration_us']:>9.1f} "
                          f"{r['algbw_gbps']:>11.2f}")
            if args.out and rank == 0:
                with open(args.out, "w") as f:
                    json.dump(result, f, indent=1)
        for f in result["failures"]:
            bad = True
            print(f"[rank {rank}] FAIL {f}")
    if not bad:
        print("PASS: two-level allreduce")
    return int(bad)


if __name__ == "__main__":
    sys.exit(main())
