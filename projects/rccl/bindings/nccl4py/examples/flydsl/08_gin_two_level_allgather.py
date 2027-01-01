#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Two-level in-place all-gather over GIN put + signal: across hosts, then inside each host.

Ranks are H hosts of L ranks each; world rank ``h * L + l``. Two splits of
the world communicator, each with its own device communicator:

* the rail (``color=l``): rank l of every host, over ``--cross`` (Anvil
  SDMA on an MI450 fabric pod, needing ``RCCL_GIN_ANVIL_FABRIC_POD=1
  RCCL_GIN_ANVIL_FABRIC_MEM=1``, or GIN proxy);
* the host (``color=h``): the L ranks of host h, over Anvil SDMA.

The output is ``nranks * size`` bytes, rank ``r``'s contribution in sub-slot
``r``, and one buffer is a window of both communicators, so every put reads
and writes the same offset. The contribution is split over ``blocks`` CTAs;
per all-gather, CTA ``b``, on chunk ``b`` of each sub-slot:

1. puts its own chunk to the rail peers, signalling ``b * H + h`` there, and
   to the other local ranks, signalling ``b * L + l`` there;
2. waits for every rail peer's signal, then puts those peers' chunks to the
   other local ranks, with the same signal as in 1;
3. waits for H signals from every other local rank.

Each put of a step has a thread of its own. An SDMA put with a signal returns
only once its copy is done, so one thread would send them one after another.
Each wait of a step has its own thread too: a wait takes time even when its
signal is already there, and one thread would add those times up.

A rank sends ``H - 1`` chunks across hosts and ``(L - 1) * H`` inside its
host, ``nranks - 1`` chunks' worth in all, like a direct all-gather (07),
but its GIN peers are ``H - 1 + L - 1`` ranks, not ``nranks - 1``. On the
SDMA backend each local peer gets its own queue and each rail peer a set of
its own while they fit the GPU's engines (RCCL_GIN_ANVIL_* logs the plan at
NCCL_DEBUG=INFO). For 32 GPUs, as 8 hosts of 4 or 4 hosts of 8, that is
11 queues, where 07 fills every engine of an MI450 GPU (12 or 16), so this
leaves engines for armed puts.

With fewer ranks step 2 costs more than it saves. ``--steps 1`` then puts each
chunk straight to every other rank and waits once. It is the same kernel with
all ranks as one host over the world communicator, so there is no rail and
nothing to forward. The default (``auto``) does that up to ``ONE_STEP_RANKS``
ranks over SDMA. On MI450 with 16 ranks it was faster up to 32 MiB per rank,
level at 64 MiB and a little slower above. Each GPU then has up to 15 GIN
peers, which can take every SDMA engine it has: ``--steps 2`` leaves some for
armed puts.

In one step ``--copy store`` leaves GIN out: CTAs store each chunk into the
peer's window through its LSA pointer, then raise a flag there. That skips the
copy engine's start-up and the signal's atomic, so it is faster until the copy
itself dominates, which is at a larger size on gfx950 than on gfx1250.
``auto`` stores below ``STORE_BELOW`` on those two, and below less than that
with more than ``STORE_RANKS`` ranks. Puts take one CTA in one step, and in
two on gfx1250, unless ``--max-blocks`` allows more: more CTAs were slower
there. In two steps on gfx950 they were faster.

Every CTA finishes an all-gather before any starts the next, so the time is
that of whole all-gathers and not of CTAs working on several at once. The
clock starts after one untimed all-gather in the same kernel: ranks start
their kernels at different times, and the first one waits for the last rank.

Checks, per size: every sub-slot against the sender's pattern, and every
signal counter of each device communicator against what the host expects.

One node, in one step, then in two as two hosts of 4 (no NCCL_HOSTID, so both
levels stay on SDMA)::

    python 08_gin_two_level_allgather.py --nranks 8
    python 08_gin_two_level_allgather.py --nranks 8 --steps 2 --local 4

Hosts of an MI450 fabric pod, one launcher per node, the same arguments on
each::

    RCCL_GIN_ANVIL_FABRIC_POD=1 RCCL_GIN_ANVIL_FABRIC_MEM=1 \\
    python 08_gin_two_level_allgather.py --nranks 32 --nodes 8 \\
        --node-rank $N --rendezvous node0:29500
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm

import nccl.core as nccl
from nccl.core.device import flydsl as rccl_fly

from gin_harness import (BACKENDS, COOP_BYTES, MAX_BLOCKS, MO_ACQUIRE, NET_BYTES, GinRank,
                         GinUnavailable, _clock, _flag_ptr, _halves, _launch_read_signals,
                         _load_u64, _put, _read_flag, _store_lsa_time, _u64, _wait, _world,
                         _write_flag, add_node_args, blocks_for, devcomm_to_device, gin_reqs,
                         human, node_kwargs, on_host, ops, pattern, probe_devcomm, run_meta,
                         run_ranks, zero_, zeros)

MIB = 1 << 20
SDMA = nccl.NcclGinType(BACKENDS["sdma"])
CROSS = {"proxy": nccl.NcclGinType(BACKENDS["proxy"]), "sdma": SDMA}
# Threads per CTA, a put or a wait each; a step with more of them than threads goes round again.
PUT_THREADS = 32
# From this many hosts, each CTA takes at least 1 MiB of a contribution over 1 MiB.
MANY_HOSTS = 4
# Up to this many ranks over SDMA, --steps auto takes one step (measured on MI450 with 8 and 16).
ONE_STEP_RANKS = 16
# Where --copy auto stores rather than puts: the GPU, and the contributions below this size with
# up to STORE_RANKS ranks. With more ranks the limit drops in proportion, so that the output at
# the limit stays the same (measured with 8 ranks on MI355X, and with 8 and 16 on MI450).
STORE_BELOW = {"gfx950": 8 * MIB, "gfx1250": MIB // 2}
STORE_RANKS = 8
STORE_THREADS = 256
STORE_MAX_BLOCKS = 64
# A chunk takes a CTA per peer, so with more ranks even one chunk takes too many.
STORE_MAX_RANKS = STORE_MAX_BLOCKS + 1
STORE_UNROLLS = (8, 4, 2, 1)
# Kernel parameter block, int64 each. BASES: per CTA, the rail signal count
# before this launch, then the host one. TIMES: per CTA, end tick, then start;
# then the CTAs done with an all-gather, summed over this launch's.
# NH and H: hosts and this rank's host, 1 and 0 with one step.
(P_RDC, P_RNET, P_HDC, P_HNET, P_COOP, P_RWIN, P_HWIN, P_BASES, P_TIMES, P_NH, P_H,
 NPARAMS) = range(12)


def ctas_for(size, hosts, cap):
    """``blocks_for``, with fewer CTAs over 1 MiB from ``MANY_HOSTS`` hosts, where fewer, larger
    puts ran faster on MI450. With 2 hosts they did not."""
    if hosts >= MANY_HOSTS and size > MIB:
        cap = min(cap, size // MIB)
    return blocks_for(size, cap)


def steps_for(steps, nranks, cross):
    """The step count for ``--steps``: 1 or 2 as given, else by rank count and backend."""
    if steps != "auto":
        return int(steps)
    return 1 if cross == "sdma" and nranks <= ONE_STEP_RANKS else 2


def copy_for(copy, size, steps, arch, lsa_all, nranks):
    """``copy``, or what ``auto`` picks: stores need one step, every rank in the LSA team and at
    most ``STORE_MAX_RANKS`` of them."""
    if copy != "auto":
        return copy
    below = max((b for a, b in STORE_BELOW.items() if arch.startswith(a)), default=0)
    below = below * STORE_RANKS // max(STORE_RANKS, nranks)
    fits = steps == 1 and lsa_all and nranks <= STORE_MAX_RANKS
    return "store" if fits and size < below else "sdma"


def store_shape(size, nranks):
    """(chunks, vector bytes, unroll) for a contribution of ``size`` bytes; each chunk has a CTA
    per peer. A chunk is a whole number of rounds of STORE_THREADS * unroll vectors, or the loop
    is not unrolled. Unrolling is worth more than CTAs, so small contributions stay whole."""
    chunks = 1 if size < 64 * 1024 else 2 if size < 256 * 1024 else 4
    while chunks > 1 and chunks * (nranks - 1) > STORE_MAX_BLOCKS:
        chunks //= 2
    chunk = size // chunks
    vec = 16 if chunk % 16 == 0 else 8
    return chunks, vec, next(u for u in STORE_UNROLLS
                             if u == 1 or chunk % (STORE_THREADS * u * vec) == 0)


@flyc.kernel
def k_two_level_allgather(p_lo: fx.Int32, p_hi: fx.Int32, chunk_lo: fx.Int32,
                          chunk_hi: fx.Int32, nblocks: fx.Int32, iters: fx.Int32):
    """One untimed all-gather, then ``iters`` timed ones; CTA b moves chunk b of every
    contribution."""
    b, _, _ = fx.block_idx
    tx, _, _ = fx.thread_idx
    bi, t = fx.Int32(b), fx.Int32(tx)
    p = ops.recombine(p_lo, p_hi)
    rdc, hdc = _load_u64(p, P_RDC), _load_u64(p, P_HDC)
    rnet = _load_u64(p, P_RNET) + _u64(bi) * NET_BYTES
    hnet = _load_u64(p, P_HNET) + _u64(bi) * NET_BYTES
    coop = _load_u64(p, P_COOP) + _u64(bi) * COOP_BYTES
    if t == 0:
        ops.coop_init_thread(coop)
        ops.gin_init(rnet, ops.gin_backend_mask_all(), rdc, fx.Int32(0))
        ops.gin_init(hnet, ops.gin_backend_mask_all(), hdc, fx.Int32(0))
    fx.gpu.barrier()
    rwin, hwin = _load_u64(p, P_RWIN), _load_u64(p, P_HWIN)
    bases, times = _load_u64(p, P_BASES), _load_u64(p, P_TIMES)
    done = times + 2 * MAX_BLOCKS * 8
    rbase = _load_u64(bases, bi)
    hbase = _load_u64(bases, fx.Int32(MAX_BLOCKS) + bi)
    rail, host = _world(rdc), _world(hdc)
    nh, h = fx.Int32(_load_u64(p, P_NH)), fx.Int32(_load_u64(p, P_H))
    nl, l, _ = host
    chunk = fx.Uint64(ops.recombine(chunk_lo, chunk_hi))
    size = chunk * _u64(nblocks)
    mine = size * _u64(h * nl + l) + chunk * _u64(bi)
    for i in fx.range(iters + 1):
        if t == 0:
            if i == 1:
                _store_lsa_time(times, fx.Int32(MAX_BLOCKS) + bi, _clock())
        for k in fx.range(t, nh - 1 + nl - 1, PUT_THREADS):
            if k < nh - 1:
                _put(rnet, rail, (h + 1 + k) % nh, rwin, mine, mine, chunk, bi * nh + h, coop)
            else:
                j = k - (nh - 1)
                _put(hnet, host, (l + 1 + j) % nl, hwin, mine, mine, chunk, bi * nl + l, coop)
        fx.gpu.barrier()
        for k in fx.range(t + 1, nh, PUT_THREADS):
            _wait(rnet, coop, bi * nh + (h + nh - k) % nh, rbase + _u64(i) + 1)
        fx.gpu.barrier()
        for k in fx.range(t, (nh - 1) * (nl - 1), PUT_THREADS):
            src = (h + nh - 1 - k // (nl - 1)) % nh
            theirs = size * _u64(src * nl + l) + chunk * _u64(bi)
            _put(hnet, host, (l + 1 + k % (nl - 1)) % nl, hwin, theirs, theirs, chunk,
                 bi * nl + l, coop)
        fx.gpu.barrier()
        for k in fx.range(t + 1, nl, PUT_THREADS):
            _wait(hnet, coop, bi * nl + (l + nl - k) % nl, hbase + _u64(nh) * (_u64(i) + 1))
        fx.gpu.barrier()
        if t == 0:
            fx.atomic_add(_flag_ptr(done), fx.Int64(1))
            seen = _read_flag(done)
            while seen < _u64(nblocks) * (_u64(i) + 1):
                seen = _read_flag(done)
        fx.gpu.barrier()
    if t == 0:
        _store_lsa_time(times, bi, _clock())
        ops.gin_flush(rnet, coop, fx.Int32(MO_ACQUIRE))
        ops.gin_flush(hnet, coop, fx.Int32(MO_ACQUIRE))


@flyc.jit
def launch_two_level_allgather(p0: fx.Int32, p1: fx.Int32, c0: fx.Int32, c1: fx.Int32,
                               nblocks: fx.Int32 = 1, iters: fx.Int32 = 1,
                               stream: fx.Stream = fx.Stream(None)):
    k_two_level_allgather(p0, p1, c0, c1, fx.Int32(nblocks), fx.Int32(iters)).launch(
        grid=(nblocks, 1, 1), block=(PUT_THREADS, 1, 1), stream=stream)


def _make_store(vec, unroll):
    words, shift = vec // 4, vec.bit_length() - 1

    def at(addr, e):
        return ops.as_global_ptr(addr + (_u64(e) << shift))

    @flyc.kernel
    def k_store_allgather(win_lo: fx.Int32, win_hi: fx.Int32, buf_lo: fx.Int32, buf_hi: fx.Int32,
                          size_lo: fx.Int32, size_hi: fx.Int32, flags_lo: fx.Int32,
                          flags_hi: fx.Int32, base_lo: fx.Int32, base_hi: fx.Int32,
                          times_lo: fx.Int32, times_hi: fx.Int32, n: fx.Int32, r: fx.Int32,
                          chunks: fx.Int32, iters: fx.Int32):
        """One step without GIN: CTA (k, c) stores chunk c of this rank's sub-slot into its k-th
        peer and raises that peer's flag for (c, this rank), then waits for the same from it."""
        bx, by, _ = fx.block_idx
        tx, _, _ = fx.thread_idx
        k, c, t = fx.Int32(bx), fx.Int32(by), fx.Int32(tx)
        win, buf = ops.recombine(win_lo, win_hi), fx.Uint64(ops.recombine(buf_lo, buf_hi))
        size = fx.Uint64(ops.recombine(size_lo, size_hi))
        flags = fx.Uint64(ops.recombine(flags_lo, flags_hi))
        base = fx.Uint64(ops.recombine(base_lo, base_hi))
        times = fx.Uint64(ops.recombine(times_lo, times_hi))
        done = times + 2 * STORE_MAX_BLOCKS * 8
        peer, b = (r + 1 + k) % n, c * (n - 1) + k
        chunk = size // _u64(chunks)
        mine = size * _u64(r) + chunk * _u64(c)
        src = buf + mine
        dst = fx.Uint64(ops.get_peer_pointer_team(win, mine, n, r, fx.Int32(1), peer))
        raised = fx.Uint64(ops.get_peer_pointer_team(win, flags + _u64(c * n + r) * 8, n, r,
                                                     fx.Int32(1), peer))
        awaited = buf + flags + _u64(c * n + peer) * 8
        nvec = fx.Int32(fx.Uint32(chunk >> shift))
        for i in fx.range(iters + 1):
            if t == 0:
                if i == 1:
                    _store_lsa_time(times, fx.Int32(STORE_MAX_BLOCKS) + b, _clock())
            for e in fx.range(t, nvec, STORE_THREADS * unroll):
                vs = [fx.generic_load(at(src, e + u * STORE_THREADS), dtype=fx.Int32, count=words)
                      for u in range(unroll)]
                for u in fx.range_constexpr(unroll):
                    fx.generic_store(at(dst, e + u * STORE_THREADS), vs[u])
            # Each thread releases its own stores before thread 0 raises the flag.
            _llvm.fence(_llvm.AtomicOrdering.release)
            fx.gpu.barrier()
            if t == 0:
                _write_flag(raised, base + _u64(i) + 1)
                seen = _read_flag(awaited)
                while seen < base + _u64(i) + 1:
                    seen = _read_flag(awaited)
                fx.atomic_add(_flag_ptr(done), fx.Int64(1))
                seen = _read_flag(done)
                while seen < _u64((n - 1) * chunks) * (_u64(i) + 1):
                    seen = _read_flag(done)
            fx.gpu.barrier()
        if t == 0:
            _store_lsa_time(times, b, _clock())

    @flyc.jit
    def launch(a0: fx.Int32, a1: fx.Int32, a2: fx.Int32, a3: fx.Int32, a4: fx.Int32,
               a5: fx.Int32, a6: fx.Int32, a7: fx.Int32, a8: fx.Int32, a9: fx.Int32,
               a10: fx.Int32, a11: fx.Int32, nranks: fx.Int32 = 1, rank: fx.Int32 = 1,
               peers: fx.Int32 = 1, chunks: fx.Int32 = 1, iters: fx.Int32 = 1,
               stream: fx.Stream = fx.Stream(None)):
        k_store_allgather(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, nranks, rank, chunks,
                          iters).launch(grid=(peers, chunks, 1), block=(STORE_THREADS, 1, 1),
                                        stream=stream)
    return launch


_STORE = {(vec, unroll): _make_store(vec, unroll) for vec in (8, 16)
          for unroll in STORE_UNROLLS}


class TwoLevelRank:
    """World communicator, its rail and host splits, one window over both, two devcomms. With
    one step, ``local`` is ``nranks``: the world communicator is the host one and there is no
    rail."""

    calibrate_clock = GinRank.calibrate_clock

    def __init__(self, rank, nranks, local, uid, out_bytes, cross, max_blocks, steps=2):
        cross_type = CROSS[cross]
        # Before any communicator, so every rank stops here and none waits on a peer.
        for gin_type in dict.fromkeys((cross_type, SDMA)):
            rccl_fly.check_gin_backend(gin_type)
        self.rank, self.nranks, self.local = rank, nranks, local
        self.hosts = nranks // local
        self.h, self.l = divmod(rank, local)
        self.device = torch.device("cuda", rank % torch.cuda.device_count())
        torch.cuda.set_device(self.device)
        self.world = nccl.Communicator.init(nranks=nranks, rank=rank, unique_id=uid)
        if steps == 1:
            self.host, self.rail = self.world, None
        else:
            self.host = self.world.split(color=self.h, key=self.l)
            self.rail = self.world.split(color=self.l, key=self.h)
        self.types = {}
        levels = [(self.host, SDMA, "host")]
        if self.rail:
            levels.append((self.rail, cross_type, "rail"))
        for comm, want, name in levels:
            self.types[name] = sorted(t.name for t in comm.properties.available_gin_types)
            if not comm.device_api_support or want not in comm.properties.available_gin_types:
                types = self.types[name]
                self._destroy_comms()
                hint = (" (SDMA across hosts needs an MI450 fabric pod and"
                        " RCCL_GIN_ANVIL_FABRIC_POD=1 RCCL_GIN_ANVIL_FABRIC_MEM=1)"
                        if (name == "rail" or steps == 1) and want == SDMA else "")
                raise GinUnavailable(f"rank {rank}: {name} communicator has GIN {types}, "
                                     f"needs {want.name}{hint}")

        # The output, then --copy store's flags: per chunk, one per source rank.
        self.flags = (out_bytes + 63) // 64 * 64
        self.raised = 0
        self.buf = nccl.torch.empty(self.flags + STORE_MAX_BLOCKS * nranks * 8, dtype=torch.uint8,
                                    device=self.device)
        zero_(self.buf)
        self.hwin = self.host.register_window(self.buf)
        self.rwin = self.rail.register_window(self.buf) if self.rail else None
        # The host devcomm first, so the rail one plans its remote queues beside the local ones.
        self.signals = dict(host=max_blocks * local)
        self.hdev = self.host.create_dev_comm(requirements=gin_reqs(SDMA, self.signals["host"]))
        self.hdc, nbytes = devcomm_to_device(self.hdev, self.device)
        # With one step the kernel sends nothing on the rail; it still sets one up, on this devcomm.
        self.rdev, self.rdc = None, self.hdc
        if self.rail:
            self.signals["rail"] = max_blocks * self.hosts
            self.rdev = self.rail.create_dev_comm(requirements=gin_reqs(cross_type,
                                                                        self.signals["rail"]))
            self.rdc, _ = devcomm_to_device(self.rdev, self.device)
        self.hnet = zeros(MAX_BLOCKS * NET_BYTES, torch.uint8, self.device)
        self.rnet = zeros(MAX_BLOCKS * NET_BYTES, torch.uint8, self.device)
        self.coop = zeros(MAX_BLOCKS * COOP_BYTES, torch.uint8, self.device)
        self.bases = zeros(2 * MAX_BLOCKS, torch.int64, self.device)
        self.times = zeros(2 * MAX_BLOCKS + 1, torch.int64, self.device)
        self.store_times = zeros(2 * STORE_MAX_BLOCKS + 1, torch.int64, self.device)
        self.out = zeros(max(64, *self.signals.values()), torch.int64, self.device)
        params = [0] * NPARAMS
        params[P_RDC], params[P_RNET] = self.rdc.data_ptr(), self.rnet.data_ptr()
        params[P_HDC], params[P_HNET] = self.hdc.data_ptr(), self.hnet.data_ptr()
        params[P_COOP] = self.coop.data_ptr()
        params[P_RWIN], params[P_HWIN] = (self.rwin or self.hwin).handle, self.hwin.handle
        params[P_BASES], params[P_TIMES] = self.bases.data_ptr(), self.times.data_ptr()
        params[P_NH], params[P_H] = self.hosts, self.h
        self.params = torch.tensor([ctypes.c_int64(v).value for v in params], dtype=torch.int64,
                                   device=self.device)
        self.tick_hz = None
        torch.cuda.synchronize()
        checks = [("host", self.hdc, (self.l, local))]
        if self.rail:
            checks.append(("rail", self.rdc, (self.h, self.hosts)))
        for name, dc, want in checks:
            got = probe_devcomm(self.out, dc, nbytes)
            if (got["rank"], got["nranks"]) != want:
                raise RuntimeError(f"{name} devcomm reads rank {got['rank']}/{got['nranks']}, "
                                   f"expected {want[0]}/{want[1]}")
            if name == "host":
                self.lsa_all = steps == 1 and got["lsa_size"] == nranks

    def launch(self, chunk, blocks, iters):
        launch_two_level_allgather(*_halves(self.params.data_ptr(), chunk), nblocks=blocks,
                                   iters=iters)

    def launch_store(self, size, iters):
        """Returns the CTAs launched. The flags count all-gathers, whatever their size."""
        chunks, vec, unroll = store_shape(size, self.nranks)
        _STORE[vec, unroll](*_halves(self.hwin.handle, self.buf.data_ptr(), size, self.flags,
                                     self.raised, self.store_times.data_ptr()),
                            nranks=self.nranks, rank=self.rank, peers=self.nranks - 1,
                            chunks=chunks, iters=iters)
        self.raised += iters + 1
        return chunks * (self.nranks - 1)

    def read_signals(self, name):
        dc, net = (self.rdc, self.rnet) if name == "rail" else (self.hdc, self.hnet)
        n = self.signals[name]
        _launch_read_signals(*_halves(dc.data_ptr(), net.data_ptr(), self.coop.data_ptr(),
                                      self.out.data_ptr()), count=n)
        torch.cuda.synchronize()
        return self.out[:n].tolist()

    def close(self):
        torch.cuda.synchronize()
        for c in (self.rdev, self.hdev, self.rwin, self.hwin):
            if c:
                c.close()
        self._destroy_comms()

    def _destroy_comms(self):
        if self.rail:
            self.rail.destroy()
            self.host.destroy()
        self.world.destroy()


def rank_main(rank, nranks, uid, backend, barrier, local, cross, sizes, max_blocks, budget, steps,
              copy):
    arch = torch.cuda.get_device_properties(rank % torch.cuda.device_count()).gcnArchName
    if max_blocks is None:
        max_blocks = 1 if steps == 1 or arch.startswith("gfx1250") else MAX_BLOCKS
    g = TwoLevelRank(rank, nranks, local, uid, nranks * max(sizes), cross, max_blocks, steps)
    if copy == "store" and not g.lsa_all:
        g.close()
        raise GinUnavailable(f"rank {rank}: --copy store needs every rank in one LSA team")
    hz = g.calibrate_clock()
    hosts = g.hosts
    rounds = [0] * max_blocks
    pad = [0] * (MAX_BLOCKS - max_blocks)
    rows, failures = [], []

    def elapsed(times, most, blocks):
        # From the last CTA's end of the untimed all-gather to the last CTA's end of them all.
        t = times.tolist()
        return (max(t[:blocks]) - max(t[most:most + blocks])) & ((1 << 64) - 1)

    def allgather(size, blocks, iters):
        g.bases.copy_(torch.tensor(rounds + pad + [hosts * n for n in rounds] + pad,
                                   dtype=torch.int64))
        zero_(g.times)
        torch.cuda.synchronize()
        barrier.wait()
        g.launch(size // blocks, blocks, iters)
        torch.cuda.synchronize()
        for b in range(blocks):
            rounds[b] += iters + 1   # with the untimed one
        return elapsed(g.times, MAX_BLOCKS, blocks)

    def store_allgather(size, iters):
        zero_(g.store_times)
        torch.cuda.synchronize()
        barrier.wait()
        blocks = g.launch_store(size, iters)
        torch.cuda.synchronize()
        return elapsed(g.store_times, STORE_MAX_BLOCKS, blocks)

    for size in sizes:
        how = copy_for(copy, size, steps, arch, g.lsa_all, nranks)
        zero_(g.buf[:g.flags])
        g.buf[rank * size:(rank + 1) * size].copy_(pattern(rank, size, g.device))
        torch.cuda.synchronize()
        iters = max(5, min(200, budget // (size * nranks)))
        warmup = max(2, iters // 10)
        if how == "store":
            blocks = store_shape(size, nranks)[0] * (nranks - 1)
            store_allgather(size, warmup)
            ticks = store_allgather(size, iters)
        else:
            blocks = ctas_for(size, hosts, max_blocks)
            allgather(size, blocks, warmup)
            ticks = allgather(size, blocks, iters)
        for peer in range(nranks):
            got = on_host(g.buf[peer * size:(peer + 1) * size])
            if not torch.equal(got, pattern(peer, size, g.device)):
                failures.append(f"rank {rank}: {human(size)} sub-slot {peer} is wrong")
        rows.append(dict(bytes=size, blocks=blocks, copy=how, iters=iters,
                         us=ticks / hz / iters * 1e6))

    barrier.wait()
    levels = [("host", g.local, g.l, hosts)]
    if g.rail:
        levels.append(("rail", hosts, g.h, 1))
    for name, n, me, per in levels:
        got = g.read_signals(name)
        want = [0 if s % n == me else per * rounds[s // n] for s in range(max_blocks * n)]
        if got != want:
            bad = [s for s in range(len(want)) if got[s] != want[s]]
            failures.append(f"rank {rank}: {len(bad)} {name} signal counter(s) off; first: "
                            f"signal {bad[0]} is {got[bad[0]]}, expected {want[bad[0]]}")
    barrier.wait()
    info = dict(host=rank // local, local_rank=rank % local, steps=steps, gin_types=g.types)
    g.close()
    return dict(rows=rows, failures=failures, tick_hz=hz, info=info)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nranks", type=int, default=min(8, torch.cuda.device_count()),
                    help="world size, over every node")
    ap.add_argument("--local", type=int, default=None,
                    help="ranks per host in two steps (default: ranks per node / --fake-hosts); "
                         "in one step all ranks are one host")
    ap.add_argument("--fake-hosts", type=int, default=1,
                    help="split each node into this many hosts by setting NCCL_HOSTID per rank")
    ap.add_argument("--cross", choices=sorted(CROSS), default="sdma",
                    help="GIN backend across hosts (sdma: one node, or an MI450 fabric pod)")
    ap.add_argument("--steps", choices=["auto", "1", "2"], default="auto",
                    help=f"1: put to every rank directly (needs --cross sdma); 2: across hosts, "
                         f"then inside each; auto: 1 up to {ONE_STEP_RANKS} ranks over sdma; "
                         "2 leaves more SDMA engines free")
    ap.add_argument("--copy", choices=["auto", "sdma", "store"], default="auto",
                    help=f"sdma: GIN puts; store: CTAs store into the peers, without GIN, in one "
                         "step only; auto: store in one step for small contributions ("
                         + ", ".join(f"{a}: below {human(b)}" for a, b in STORE_BELOW.items())
                         + f"; less above {STORE_RANKS} ranks), else sdma")
    ap.add_argument("--min", type=int, default=8, help="smallest contribution per rank, bytes")
    ap.add_argument("--max", type=int, default=16 * MIB, help="largest contribution per rank")
    ap.add_argument("--sizes", help="comma-separated contributions (powers of two); overrides "
                    "--min and --max")
    ap.add_argument("--max-blocks", type=int, default=None,
                    help=f"most CTAs per contribution with puts, up to {MAX_BLOCKS} (default: "
                         f"{MAX_BLOCKS}, or 1 in one step and on gfx1250)")
    ap.add_argument("--budget", type=int, default=2048 * MIB,
                    help="output bytes per size; sets the iteration count")
    ap.add_argument("--require", action="store_true",
                    help="fail, rather than skip, when a backend does not come up")
    ap.add_argument("--out", help="write the results as JSON (node 0 only)")
    ap.add_argument("--timeout", type=float, default=1800.0)
    add_node_args(ap)
    args = ap.parse_args()

    per_node = args.nranks // args.nodes
    if args.fake_hosts < 1 or per_node % args.fake_hosts:
        print(f"--fake-hosts {args.fake_hosts} does not divide the {per_node} ranks of a node")
        return 1
    steps = steps_for(args.steps, args.nranks, args.cross)
    if steps == 1 and args.cross != "sdma":
        print("--steps 1 puts to every rank over SDMA, so it needs --cross sdma")
        return 1
    if steps == 2 and args.copy == "store":
        print("--copy store needs one step")
        return 1
    if args.copy == "store" and args.nranks > STORE_MAX_RANKS:
        print(f"--copy store takes at most {STORE_MAX_RANKS} ranks, got {args.nranks}")
        return 1
    if args.nranks < 2:
        print(f"needs 2 or more ranks, got {args.nranks}")
        return 1
    split = args.local or per_node // args.fake_hosts
    # One step runs all ranks as one host, whatever the split.
    local = args.nranks if steps == 1 else split
    if steps == 2 and (local < 2 or per_node % local or args.nranks // local < 2):
        print(f"two steps need 2 or more hosts of 2 or more ranks, each host on one node; got "
              f"{args.nranks} ranks over {args.nodes} node(s), {local} per host (see --local)")
        return 1
    hosts = args.nranks // local
    if args.max_blocks is not None and not 1 <= args.max_blocks <= MAX_BLOCKS:
        print(f"--max-blocks must be in [1, {MAX_BLOCKS}]")
        return 1
    sizes = ([int(x) for x in args.sizes.split(",")] if args.sizes else
             [1 << i for i in range(args.min.bit_length() - 1, args.max.bit_length())])
    if any(s < 8 or s & (s - 1) for s in sizes):
        print("sizes must be powers of two of at least 8 bytes")
        return 1

    def rank_env(r):
        if args.fake_hosts == 1:
            return {}
        return {"NCCL_HOSTID": f"two-level-host-{r // split}"}

    # List only the backends this run uses (see 04): one that cannot connect turns GIN off.
    gin_types = dict.fromkeys((CROSS[args.cross], SDMA))
    env = {"RCCL_GIN_TYPE_LIST": ",".join(str(int(t)) for t in gin_types)}
    layout = (f"one host of {local}, over sdma" if steps == 1 else
              f"{hosts} hosts of {local}, across hosts over {args.cross}, inside over sdma")
    print(f"\n===== two-level all-gather: {args.nranks} ranks, {layout}, {steps} step(s) =====",
          flush=True)
    res = run_ranks(rank_main, args.nranks, None, timeout=args.timeout, env=env,
                    rank_env=rank_env, local=local, cross=args.cross, sizes=sizes,
                    max_blocks=args.max_blocks, budget=args.budget, steps=steps, copy=args.copy,
                    **node_kwargs(args))
    statuses = {s for s, _ in res.values()}
    if statuses == {"unavailable"} and not args.require:
        print(f"SKIP: {next(iter(res.values()))[1]}")
        return 0
    failed = False
    for rank in sorted(res):
        status, result = res[rank]
        if status != "ok":
            failed = True
            print(f"[rank {rank}] {status.upper()}\n{result}")
            continue
        for f in result["failures"]:
            failed = True
            print(f"[rank {rank}] FAIL {f}")
    if failed:
        return 1
    ours = sorted(res)
    print(f"[rank {ours[0]}] {json.dumps(res[ours[0]][1]['info'])}")
    print(f"ranks {ours[0]}-{ours[-1]} on this node; the slowest of them per size")
    print("| size per rank | output | CTAs | time (us) | algbw (GB/s) | copy |")
    print("|---|---|---|---|---|---|")
    rows = []
    for i, size in enumerate(sizes):
        us = max(res[r][1]["rows"][i]["us"] for r in ours)
        row = res[ours[0]][1]["rows"][i]
        rows.append(dict(bytes=size, blocks=row["blocks"], copy=row["copy"], iters=row["iters"],
                         us=us))
        print(f"| {human(size)} | {human(size * args.nranks)} | {row['blocks']} | {us:.2f} "
              f"| {size * args.nranks / us / 1e3:.2f} | {row['copy']} |")
    print("PASS: two-level all-gather")
    if args.out and args.node_rank == 0:
        with open(args.out, "w") as f:
            json.dump(dict(meta=run_meta(), nranks=args.nranks, hosts=hosts, local=local,
                           cross=args.cross, steps=steps, results=rows), f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
