# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Host setup and FlyDSL kernels shared by the GIN examples.

One process per GPU. Each rank registers one window laid out as
``[src | dst]`` (``slot`` bytes each) and passes the kernels:

* a device copy of its ``ncclDevComm`` -- nccl4py holds the struct in host
  memory, and ``ncclGin_C`` keeps a reference to it, so the copy has to stay
  alive for as long as kernels use it;
* caller storage for ``ncclGin_C`` and ``ncclCoopAny``.

The GIN backend is chosen at communicator init by ``NCCL_GIN_TYPE``
(:data:`BACKENDS`), so a single bitcode built with proxy + Anvil SDMA serves
both. Signals are cumulative across launches; the host tracks how many each
rank has received and passes the running total in, so a lost or duplicated
signal shows up as a hang or a count mismatch rather than going unnoticed.
"""

from __future__ import annotations

import ctypes
import multiprocessing as mp
import os
import time
import traceback

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm

import nccl.core as nccl
from nccl.bindings import nccl as _nccl_bindings
from nccl.core.device import flydsl as rccl_fly
from nccl.core.device.flydsl import COOP_ANY_BYTES, ops

# NCCL_GIN_TYPE values (ncclGinType_t in core.h). "lsa" is the no-GIN baseline:
# CTAs store straight into the peer's window over the LSA (XGMI) mapping.
BACKENDS = {"proxy": 2, "sdma": 7, "lsa": None}

LSA_THREADS = 256
LSA_MAX_BLOCKS = 64
LSA_BLOCK_BYTES = 64 * 1024     # one CTA per this many bytes, up to LSA_MAX_BLOCKS
# Per-CTA flags after the two slots: data flags, then ack flags.
FLAG_BYTES = 2 * LSA_MAX_BLOCKS * 8

# Caller storage for one ncclGin_C; the probe kernel checks gin_sizeof() fits.
NET_BYTES = 4096
COOP_BYTES = (COOP_ANY_BYTES + 63) // 64 * 64

SIG_DATA = 0
SIG_ACK = 1
SIG_BLOCK0 = 2          # all-pairs kernel: block b waits on SIG_BLOCK0 + b
MAX_BLOCKS = 16
NUM_SIGNALS = SIG_BLOCK0 + MAX_BLOCKS

# cuda::memory_order / cuda::thread_scope / ncclGinSignalOp_t as RCCL's
# hip_compat.h and gin_device_host_common.h define them.
MO_RELAXED = 0
MO_ACQUIRE = 2
SCOPE_THREAD = 0
SCOPE_DEVICE = 2
SIGNAL_INC = 0


# ---------------------------------------------------------------------------
# Device helpers
# ---------------------------------------------------------------------------

def _clock():
    """Constant-rate device counter (s_memrealtime on gfx9)."""
    i64 = ir.IntegerType.get_signless(64)
    return fx.Uint64(_llvm.call_intrinsic(i64, "llvm.readsteadycounter", [], [], []))


def _store_u64(addr, idx, val):
    v = fx.Uint64(val)
    for half, word in ((0, v & 0xFFFFFFFF), (1, v >> 32)):
        ptr = ops.as_global_ptr(fx.Uint64(addr) + fx.Uint64(fx.Uint32(idx * 2 + half)) * 4)
        fx.generic_store(ptr, fx.Int32(fx.Uint32(word)),
                         memory_order=fx.AtomicOrdering.Monotonic, syncscope="one-as")


def _store_lsa_time(addr, idx, val):
    """Store at a per-CTA index (a device value, unlike _store_u64's constant)."""
    fx.generic_store(_flag_ptr(fx.Uint64(addr) + _u64(idx) * 8), fx.Int64(val),
                     memory_order=fx.AtomicOrdering.Monotonic)


def _load_u64(addr, idx):
    words = []
    for half in (0, 1):
        ptr = ops.as_global_ptr(fx.Uint64(addr) + (_u64(idx) * 2 + half) * 4)
        words.append(_u64(fx.generic_load(ptr, dtype=fx.Int32)))
    return words[0] | (words[1] << 32)


def _u64(i32_value):
    return fx.Uint64(fx.Uint32(i32_value))


def _world(dc):
    return (fx.Int32(ops.world_nranks(dc)), fx.Int32(ops.world_rank(dc)),
            fx.Int32(ops.world_stride(dc)))


def _put(net, team, peer, win, dst_off, src_off, nbytes, signal, coop):
    n, r, s = team
    ops.gin_put(net, n, r, s, fx.Int32(peer),
                win, fx.Uint64(dst_off), win, fx.Uint64(src_off), fx.Uint64(nbytes),
                fx.Int32(1), fx.Uint32(signal), fx.Int32(SIGNAL_INC), fx.Uint64(0),
                fx.Int32(0), fx.Uint32(0),
                coop, fx.Int32(SCOPE_THREAD), fx.Int32(SCOPE_DEVICE))


def _signal(net, team, peer, signal, coop):
    n, r, s = team
    ops.gin_signal(net, n, r, s, fx.Int32(peer),
                   fx.Int32(1), fx.Uint32(signal), fx.Int32(SIGNAL_INC), fx.Uint64(0),
                   coop, fx.Int32(SCOPE_THREAD), fx.Int32(SCOPE_DEVICE))


def _wait(net, coop, signal, least):
    ops.gin_wait_signal(net, coop, fx.Uint32(signal), fx.Uint64(least),
                        fx.Int32(64), fx.Int32(MO_ACQUIRE))


def _setup(dc_lo, dc_hi, net_lo, net_hi, coop_lo, coop_hi):
    dc = ops.recombine(dc_lo, dc_hi)
    net = ops.recombine(net_lo, net_hi)
    coop = ops.recombine(coop_lo, coop_hi)
    ops.coop_init_thread(coop)
    ops.gin_init(net, ops.gin_backend_mask_all(), dc, fx.Int32(0))
    return dc, net, coop


# ---------------------------------------------------------------------------
# Kernels (one thread unless noted)
# ---------------------------------------------------------------------------

@flyc.kernel
def k_probe(out_lo: fx.Int32, out_hi: fx.Int32, dc_lo: fx.Int32, dc_hi: fx.Int32):
    out = ops.recombine(out_lo, out_hi)
    dc = ops.recombine(dc_lo, dc_hi)
    _store_u64(out, 0, ops.gin_sizeof())
    _store_u64(out, 1, ops.devcomm_sizeof())
    _store_u64(out, 2, _u64(ops.devcomm_rank(dc)))
    _store_u64(out, 3, _u64(ops.devcomm_nranks(dc)))
    _store_u64(out, 4, _u64(ops.devcomm_lsa_size(dc)))
    _store_u64(out, 5, fx.Uint64(ops.gin_backend_mask_all()))
    _store_u64(out, 6, _clock())


@flyc.kernel
def k_spin(out_lo: fx.Int32, out_hi: fx.Int32, ticks_lo: fx.Int32, ticks_hi: fx.Int32):
    out = ops.recombine(out_lo, out_hi)
    ticks = fx.Uint64(ops.recombine(ticks_lo, ticks_hi))
    t0 = _clock()
    t = t0
    while (t - t0) < ticks:
        t = _clock()
    _store_u64(out, 0, t - t0)


@flyc.kernel
def k_read_signals(dc_lo: fx.Int32, dc_hi: fx.Int32, net_lo: fx.Int32, net_hi: fx.Int32,
                   coop_lo: fx.Int32, coop_hi: fx.Int32, out_lo: fx.Int32, out_hi: fx.Int32):
    _, net, _ = _setup(dc_lo, dc_hi, net_lo, net_hi, coop_lo, coop_hi)
    out = ops.recombine(out_lo, out_hi)
    for s in fx.range_constexpr(NUM_SIGNALS):
        _store_u64(out, s, ops.gin_read_signal(net, fx.Uint32(s), fx.Int32(64),
                                               fx.Int32(MO_RELAXED)))


@flyc.kernel
def k_pingpong(dc_lo: fx.Int32, dc_hi: fx.Int32, net_lo: fx.Int32, net_hi: fx.Int32,
               coop_lo: fx.Int32, coop_hi: fx.Int32, win_lo: fx.Int32, win_hi: fx.Int32,
               out_lo: fx.Int32, out_hi: fx.Int32, peer: fx.Int32, initiator: fx.Int32,
               slot_lo: fx.Int32, slot_hi: fx.Int32, nbytes_lo: fx.Int32, nbytes_hi: fx.Int32,
               base_lo: fx.Int32, base_hi: fx.Int32, warmup: fx.Int32, iters: fx.Int32):
    """Put+signal ping-pong; the initiator times ``iters`` round trips."""
    dc, net, coop = _setup(dc_lo, dc_hi, net_lo, net_hi, coop_lo, coop_hi)
    win = ops.recombine(win_lo, win_hi)
    out = ops.recombine(out_lo, out_hi)
    slot = fx.Uint64(ops.recombine(slot_lo, slot_hi))
    nbytes = fx.Uint64(ops.recombine(nbytes_lo, nbytes_hi))
    base = fx.Uint64(ops.recombine(base_lo, base_hi))
    team = _world(dc)
    if initiator != 0:
        for i in fx.range(warmup):
            _put(net, team, peer, win, slot, 0, nbytes, SIG_DATA, coop)
            _wait(net, coop, SIG_DATA, base + _u64(i) + 1)
        t0 = _clock()
        for i in fx.range(iters):
            _put(net, team, peer, win, slot, 0, nbytes, SIG_DATA, coop)
            _wait(net, coop, SIG_DATA, base + _u64(warmup) + _u64(i) + 1)
        t1 = _clock()
        _store_u64(out, 0, t0)
        _store_u64(out, 1, t1)
    else:
        for i in fx.range(warmup + iters):
            _wait(net, coop, SIG_DATA, base + _u64(i) + 1)
            _put(net, team, peer, win, slot, 0, nbytes, SIG_DATA, coop)
    ops.gin_flush(net, coop, fx.Int32(MO_ACQUIRE))


@flyc.kernel
def k_stream(dc_lo: fx.Int32, dc_hi: fx.Int32, net_lo: fx.Int32, net_hi: fx.Int32,
             coop_lo: fx.Int32, coop_hi: fx.Int32, win_lo: fx.Int32, win_hi: fx.Int32,
             out_lo: fx.Int32, out_hi: fx.Int32, peer: fx.Int32, initiator: fx.Int32,
             slot_lo: fx.Int32, slot_hi: fx.Int32, nbytes_lo: fx.Int32, nbytes_hi: fx.Int32,
             base_lo: fx.Int32, base_hi: fx.Int32, iters: fx.Int32):
    """One-way bandwidth: ``iters`` back-to-back put+signal, then one ack."""
    dc, net, coop = _setup(dc_lo, dc_hi, net_lo, net_hi, coop_lo, coop_hi)
    win = ops.recombine(win_lo, win_hi)
    out = ops.recombine(out_lo, out_hi)
    slot = fx.Uint64(ops.recombine(slot_lo, slot_hi))
    nbytes = fx.Uint64(ops.recombine(nbytes_lo, nbytes_hi))
    base = fx.Uint64(ops.recombine(base_lo, base_hi))
    team = _world(dc)
    if initiator != 0:
        t0 = _clock()
        for i in fx.range(iters):
            _put(net, team, peer, win, slot, 0, nbytes, SIG_DATA, coop)
        _wait(net, coop, SIG_ACK, base + 1)
        t1 = _clock()
        _store_u64(out, 0, t0)
        _store_u64(out, 1, t1)
    else:
        _wait(net, coop, SIG_DATA, base + _u64(iters))
        _signal(net, team, peer, SIG_ACK, coop)
    ops.gin_flush(net, coop, fx.Int32(MO_ACQUIRE))


@flyc.kernel
def k_allpairs(dc_lo: fx.Int32, dc_hi: fx.Int32, net_lo: fx.Int32, net_hi: fx.Int32,
               coop_lo: fx.Int32, coop_hi: fx.Int32, win_lo: fx.Int32, win_hi: fx.Int32,
               slot_lo: fx.Int32, slot_hi: fx.Int32, chunk_lo: fx.Int32, chunk_hi: fx.Int32,
               bases_lo: fx.Int32, bases_hi: fx.Int32, nblocks: fx.Int32):
    """Every rank sends ``nblocks`` chunks to every peer; one thread per block.

    The destination slot is split into ``nranks`` sub-slots of
    ``nblocks * chunk`` bytes. Block b of rank r writes chunk b of sub-slot r
    on every peer and signals ``SIG_BLOCK0 + b``, so each block drives its own
    SDMA queue and its own signal. ``bases[b]`` is that signal's count so far;
    it differs per block once launches use different block counts.
    """
    b, _, _ = fx.block_idx
    bi = fx.Int32(b)
    dc = ops.recombine(dc_lo, dc_hi)
    net = fx.Uint64(ops.recombine(net_lo, net_hi)) + _u64(bi) * NET_BYTES
    coop = fx.Uint64(ops.recombine(coop_lo, coop_hi)) + _u64(bi) * COOP_BYTES
    ops.coop_init_thread(coop)
    ops.gin_init(net, ops.gin_backend_mask_all(), dc, fx.Int32(0))
    win = ops.recombine(win_lo, win_hi)
    slot = fx.Uint64(ops.recombine(slot_lo, slot_hi))
    chunk = fx.Uint64(ops.recombine(chunk_lo, chunk_hi))
    base = _load_u64(ops.recombine(bases_lo, bases_hi), bi)
    team = _world(dc)
    n, r, _ = team
    sub = chunk * _u64(nblocks)
    src = chunk * _u64(bi)
    dst = slot + sub * _u64(r) + src
    sig = fx.Int32(SIG_BLOCK0) + bi
    for k in fx.range(fx.Int32(1), n):
        _put(net, team, (r + k) % n, win, dst, src, chunk, sig, coop)
    _wait(net, coop, sig, base + _u64(n) - 1)
    ops.gin_flush(net, coop, fx.Int32(MO_ACQUIRE))


# ---------------------------------------------------------------------------
# LSA baseline: LSA_THREADS per CTA, CTA b owns chunk b and flag b
# ---------------------------------------------------------------------------

def lsa_shape(nbytes):
    """(vector bytes, CTAs) for an LSA transfer of ``nbytes`` (a multiple of 8)."""
    vec = 16 if nbytes % 16 == 0 else 8
    blocks = max(1, min(LSA_MAX_BLOCKS, nbytes // LSA_BLOCK_BYTES))
    while nbytes % (blocks * vec):
        blocks //= 2
    return vec, blocks


def _flag_ptr(addr):
    return fx.inttoptr(fx.PointerType.get(fx.Int64.ir_type, fx.AddressSpace.Global, 8),
                       fx.Uint64(addr))


def _read_flag(flag):
    return fx.Uint64(fx.generic_load(_flag_ptr(flag), dtype=fx.Int64,
                                     memory_order=fx.AtomicOrdering.Acquire))


def _write_flag(flag, value):
    fx.generic_store(_flag_ptr(flag), fx.Int64(value), memory_order=fx.AtomicOrdering.Release)


def _make_lsa(vec):
    # FlyDSL rewrites control flow in the kernel body only, so the loops and
    # branches stay there; helpers are straight-line.
    words, shift = vec // 4, vec.bit_length() - 1

    def copy_one(src, dst, e):
        off = _u64(e) << shift
        v = fx.generic_load(ops.as_global_ptr(src + off), dtype=fx.Int32, count=words)
        fx.generic_store(ops.as_global_ptr(dst + off), v)

    def publish():
        # Each thread releases its own peer stores before thread 0 raises the flag.
        _llvm.fence(_llvm.AtomicOrdering.release)
        fx.gpu.barrier()

    def prologue(win_lo, win_hi, buf_lo, buf_hi, bases_lo, bases_hi, slot_lo, slot_hi,
                 chunk_lo, chunk_hi, nranks, rank, peer):
        bx, _, _ = fx.block_idx
        tx, _, _ = fx.thread_idx
        b, t = fx.Int32(bx), fx.Int32(tx)
        win = ops.recombine(win_lo, win_hi)
        buf = fx.Uint64(ops.recombine(buf_lo, buf_hi))
        bases = ops.recombine(bases_lo, bases_hi)
        slot = fx.Uint64(ops.recombine(slot_lo, slot_hi))
        chunk = fx.Uint64(ops.recombine(chunk_lo, chunk_hi))
        off = chunk * _u64(b)

        def lsa_ptr(offset, who):
            return fx.Uint64(ops.get_peer_pointer_team(win, offset, nranks, rank,
                                                       fx.Int32(1), who))

        # Flags are absolute counts. ``bases`` holds, per CTA, how many times
        # each flag has been raised: own data, own ack, peer data, peer ack.
        data_flag = slot * 2 + _u64(b) * 8
        ack_flag = data_flag + LSA_MAX_BLOCKS * 8
        m = LSA_MAX_BLOCKS
        return dict(b=b, t=t, chunk=chunk, src=buf + off, dst=lsa_ptr(slot + off, peer),
                    peer_data=lsa_ptr(data_flag, peer), my_data=lsa_ptr(data_flag, rank),
                    peer_ack=lsa_ptr(ack_flag, peer), my_ack=lsa_ptr(ack_flag, rank),
                    base=_load_u64(bases, b), ack_base=_load_u64(bases, b + m),
                    peer_base=_load_u64(bases, b + 2 * m),
                    peer_ack_base=_load_u64(bases, b + 3 * m))

    @flyc.kernel
    def k_lsa_pingpong(win_lo: fx.Int32, win_hi: fx.Int32, buf_lo: fx.Int32, buf_hi: fx.Int32,
                       bases_lo: fx.Int32, bases_hi: fx.Int32, slot_lo: fx.Int32,
                       slot_hi: fx.Int32, chunk_lo: fx.Int32, chunk_hi: fx.Int32,
                       out_lo: fx.Int32, out_hi: fx.Int32, nranks: fx.Int32, rank: fx.Int32,
                       peer: fx.Int32, initiator: fx.Int32, warmup: fx.Int32, iters: fx.Int32):
        """The responder waits before it copies, the initiator after."""
        c = prologue(win_lo, win_hi, buf_lo, buf_hi, bases_lo, bases_hi, slot_lo, slot_hi,
                     chunk_lo, chunk_hi, nranks, rank, peer)
        t, b, src, dst = c["t"], c["b"], c["src"], c["dst"]
        my_flag, peer_flag = c["my_data"], c["peer_data"]
        base, peer_base = c["base"], c["peer_base"]
        nvec = fx.Int32(fx.Uint32(c["chunk"] >> shift))
        out = ops.recombine(out_lo, out_hi)
        for i in fx.range(warmup + iters):
            n = base + _u64(i) + 1
            if i == warmup:
                if t == 0:
                    _store_lsa_time(out, b, _clock())
            if initiator == 0:
                if t == 0:
                    v = _read_flag(my_flag)
                    while v < n:
                        v = _read_flag(my_flag)
                fx.gpu.barrier()
            for e in fx.range(t, nvec, LSA_THREADS):
                copy_one(src, dst, e)
            publish()
            if t == 0:
                _write_flag(peer_flag, peer_base + _u64(i) + 1)
            if initiator != 0:
                if t == 0:
                    v = _read_flag(my_flag)
                    while v < n:
                        v = _read_flag(my_flag)
                fx.gpu.barrier()
        if t == 0:
            _store_lsa_time(out, b + LSA_MAX_BLOCKS, _clock())

    @flyc.kernel
    def k_lsa_stream(win_lo: fx.Int32, win_hi: fx.Int32, buf_lo: fx.Int32, buf_hi: fx.Int32,
                     bases_lo: fx.Int32, bases_hi: fx.Int32, slot_lo: fx.Int32,
                     slot_hi: fx.Int32, chunk_lo: fx.Int32, chunk_hi: fx.Int32,
                     out_lo: fx.Int32, out_hi: fx.Int32, nranks: fx.Int32, rank: fx.Int32,
                     peer: fx.Int32, initiator: fx.Int32, iters: fx.Int32):
        """``iters`` copies, then one flag; the receiver acks it."""
        c = prologue(win_lo, win_hi, buf_lo, buf_hi, bases_lo, bases_hi, slot_lo, slot_hi,
                     chunk_lo, chunk_hi, nranks, rank, peer)
        t, b, src, dst = c["t"], c["b"], c["src"], c["dst"]
        nvec = fx.Int32(fx.Uint32(c["chunk"] >> shift))
        out = ops.recombine(out_lo, out_hi)
        if initiator != 0:
            if t == 0:
                _store_lsa_time(out, b, _clock())
            for i in fx.range(iters):
                for e in fx.range(t, nvec, LSA_THREADS):
                    copy_one(src, dst, e)
            publish()
            if t == 0:
                _write_flag(c["peer_data"], c["peer_base"] + 1)
                ack_n = c["ack_base"] + 1
                v = _read_flag(c["my_ack"])
                while v < ack_n:
                    v = _read_flag(c["my_ack"])
                _store_lsa_time(out, b + LSA_MAX_BLOCKS, _clock())
        else:
            if t == 0:
                data_n = c["base"] + 1
                v = _read_flag(c["my_data"])
                while v < data_n:
                    v = _read_flag(c["my_data"])
                _write_flag(c["peer_ack"], c["peer_ack_base"] + 1)

    @flyc.jit
    def launch_pingpong(a0: fx.Int32, a1: fx.Int32, a2: fx.Int32, a3: fx.Int32, a4: fx.Int32,
                        a5: fx.Int32, a6: fx.Int32, a7: fx.Int32, a8: fx.Int32, a9: fx.Int32,
                        a10: fx.Int32, a11: fx.Int32, nranks: fx.Int32, rank: fx.Int32,
                        peer: fx.Int32, initiator: fx.Int32, warmup: fx.Int32, iters: fx.Int32,
                        blocks: fx.Int32 = 1, stream: fx.Stream = fx.Stream(None)):
        k_lsa_pingpong(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, nranks, rank, peer,
                       initiator, warmup, iters).launch(
            grid=(blocks, 1, 1), block=(LSA_THREADS, 1, 1), stream=stream)

    @flyc.jit
    def launch_stream(a0: fx.Int32, a1: fx.Int32, a2: fx.Int32, a3: fx.Int32, a4: fx.Int32,
                      a5: fx.Int32, a6: fx.Int32, a7: fx.Int32, a8: fx.Int32, a9: fx.Int32,
                      a10: fx.Int32, a11: fx.Int32, nranks: fx.Int32, rank: fx.Int32,
                      peer: fx.Int32, initiator: fx.Int32, iters: fx.Int32,
                      blocks: fx.Int32 = 1, stream: fx.Stream = fx.Stream(None)):
        k_lsa_stream(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, nranks, rank, peer,
                     initiator, iters).launch(
            grid=(blocks, 1, 1), block=(LSA_THREADS, 1, 1), stream=stream)

    return launch_pingpong, launch_stream


_LSA = {vec: _make_lsa(vec) for vec in (8, 16)}


# ---------------------------------------------------------------------------
# Launchers
# ---------------------------------------------------------------------------

def _halves(*vals):
    out = []
    for v in vals:
        lo, hi = ops.split_pointer(v)
        out += [fx.Int32(ctypes.c_int32(lo).value), fx.Int32(ctypes.c_int32(hi).value)]
    return out


@flyc.jit
def _launch_probe(a: fx.Int32, b: fx.Int32, c: fx.Int32, d: fx.Int32,
                  stream: fx.Stream = fx.Stream(None)):
    k_probe(a, b, c, d).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


@flyc.jit
def _launch_spin(a: fx.Int32, b: fx.Int32, c: fx.Int32, d: fx.Int32,
                 stream: fx.Stream = fx.Stream(None)):
    k_spin(a, b, c, d).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


@flyc.jit
def _launch_read_signals(a: fx.Int32, b: fx.Int32, c: fx.Int32, d: fx.Int32,
                         e: fx.Int32, f: fx.Int32, g: fx.Int32, h: fx.Int32,
                         stream: fx.Stream = fx.Stream(None)):
    k_read_signals(a, b, c, d, e, f, g, h).launch(grid=(1, 1, 1), block=(1, 1, 1),
                                                  stream=stream)


@flyc.jit
def _launch_pingpong(a0: fx.Int32, a1: fx.Int32, a2: fx.Int32, a3: fx.Int32, a4: fx.Int32,
                     a5: fx.Int32, a6: fx.Int32, a7: fx.Int32, a8: fx.Int32, a9: fx.Int32,
                     peer: fx.Int32, initiator: fx.Int32, s0: fx.Int32, s1: fx.Int32,
                     n0: fx.Int32, n1: fx.Int32, b0: fx.Int32, b1: fx.Int32,
                     warmup: fx.Int32, iters: fx.Int32,
                     stream: fx.Stream = fx.Stream(None)):
    k_pingpong(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, peer, initiator,
               s0, s1, n0, n1, b0, b1, warmup, iters).launch(
        grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


@flyc.jit
def _launch_stream(a0: fx.Int32, a1: fx.Int32, a2: fx.Int32, a3: fx.Int32, a4: fx.Int32,
                   a5: fx.Int32, a6: fx.Int32, a7: fx.Int32, a8: fx.Int32, a9: fx.Int32,
                   peer: fx.Int32, initiator: fx.Int32, s0: fx.Int32, s1: fx.Int32,
                   n0: fx.Int32, n1: fx.Int32, b0: fx.Int32, b1: fx.Int32, iters: fx.Int32,
                   stream: fx.Stream = fx.Stream(None)):
    k_stream(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, peer, initiator,
             s0, s1, n0, n1, b0, b1, iters).launch(
        grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


@flyc.jit
def _launch_allpairs(a0: fx.Int32, a1: fx.Int32, a2: fx.Int32, a3: fx.Int32, a4: fx.Int32,
                     a5: fx.Int32, a6: fx.Int32, a7: fx.Int32, s0: fx.Int32, s1: fx.Int32,
                     c0: fx.Int32, c1: fx.Int32, b0: fx.Int32, b1: fx.Int32,
                     nblocks: fx.Int32 = 1, stream: fx.Stream = fx.Stream(None)):
    k_allpairs(a0, a1, a2, a3, a4, a5, a6, a7, s0, s1, c0, c1, b0, b1,
               fx.Int32(nblocks)).launch(
        grid=(nblocks, 1, 1), block=(1, 1, 1), stream=stream)


# ---------------------------------------------------------------------------
# Per-rank host state
# ---------------------------------------------------------------------------

class GinUnavailable(RuntimeError):
    """The communicator came up without the requested GIN backend."""


def pattern(rank: int, nbytes: int, device) -> torch.Tensor:
    """Per-rank byte pattern from a hash of the offset, so a misplaced copy shows up."""
    i = torch.arange(nbytes, dtype=torch.int64, device=device)
    x = (i * 0x9E3779B1) & 0xFFFFFFFF
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x = x ^ (x >> 15)
    return ((x + rank * 29 + 1) & 0xFF).to(torch.uint8)


class GinRank:
    """One rank's communicator, window, device communicator and scratch."""

    def __init__(self, rank: int, nranks: int, uid, slot_bytes: int, backend: str,
                 world_gin_barriers: int = 0):
        self.rank, self.nranks, self.slot = rank, nranks, slot_bytes
        self.device = torch.device("cuda", rank % torch.cuda.device_count())
        torch.cuda.set_device(self.device)
        self.comm = nccl.Communicator.init(nranks=nranks, rank=rank, unique_id=uid)
        self.gin = BACKENDS[backend] is not None
        if self.gin:
            want = nccl.NcclGinType(BACKENDS[backend])
            got, api = self.comm.gin_type, self.comm.device_api_support
            if not api or got != want:
                self.comm.destroy()
                raise GinUnavailable(f"rank {rank}: wanted GIN {want.name}, communicator has "
                                     f"{got.name} (device_api_support={api})")
            rccl_fly.check_gin_backend(self.comm)

        self.buf = nccl.torch.empty(2 * slot_bytes + FLAG_BYTES, dtype=torch.uint8,
                                    device=self.device)
        self.buf[2 * slot_bytes:].zero_()
        self.window = self.comm.register_window(self.buf)
        if self.gin:
            reqs = nccl.NCCLDevCommRequirements(
                gin_connection_type=nccl.NcclGinConnectionType.FULL,
                gin_context_count=1,
                gin_signal_count=NUM_SIGNALS,
                gin_counter_count=1,
                world_gin_barrier_count=world_gin_barriers or None,
            )
        else:
            reqs = nccl.NCCLDevCommRequirements()
        self.dev_comm = self.comm.create_dev_comm(requirements=reqs)

        nbytes = _nccl_bindings.dev_comm_dtype.itemsize
        host = bytearray(ctypes.string_at(self.dev_comm.ptr, nbytes))
        self.dc = torch.frombuffer(host, dtype=torch.uint8).to(self.device)
        self.net = torch.zeros(MAX_BLOCKS * NET_BYTES, dtype=torch.uint8, device=self.device)
        self.coop = torch.zeros(MAX_BLOCKS * COOP_BYTES, dtype=torch.uint8, device=self.device)
        self.out = torch.zeros(64, dtype=torch.int64, device=self.device)
        self.bases = torch.zeros(MAX_BLOCKS, dtype=torch.int64, device=self.device)
        self.received = [0] * NUM_SIGNALS
        # Per rank: how many times each of its LSA flags was raised, data
        # flags then ack flags. Both sides of a pair keep both ranks' counts.
        self.lsa_raised = {r: [0] * (2 * LSA_MAX_BLOCKS) for r in range(nranks)}
        self.lsa_bases = torch.zeros(4 * LSA_MAX_BLOCKS, dtype=torch.int64, device=self.device)
        # Per-CTA start ticks, then per-CTA end ticks.
        self.lsa_times = torch.zeros(2 * LSA_MAX_BLOCKS, dtype=torch.int64, device=self.device)
        torch.cuda.synchronize()
        self.probe = self._probe(nbytes)
        self.tick_hz = None

    # -- checks ------------------------------------------------------------

    def _probe(self, host_devcomm_bytes):
        _launch_probe(*_halves(self.out.data_ptr(), self.dc.data_ptr()))
        torch.cuda.synchronize()
        gin_bytes, devcomm_bytes, rank, nranks, lsa_size, mask, _ = self.out[:7].tolist()
        info = dict(gin_bytes=gin_bytes, devcomm_bytes=devcomm_bytes, rank=rank,
                    nranks=nranks, lsa_size=lsa_size, mask=mask,
                    host_devcomm_bytes=host_devcomm_bytes)
        if gin_bytes > NET_BYTES:
            raise RuntimeError(f"ncclGin_C is {gin_bytes} B; raise NET_BYTES ({NET_BYTES})")
        if devcomm_bytes > host_devcomm_bytes:
            raise RuntimeError(f"nccl4py's ncclDevComm is {host_devcomm_bytes} B but RCCL's is "
                               f"{devcomm_bytes} B; the device copy would be truncated")
        if (rank, nranks) != (self.rank, self.nranks):
            raise RuntimeError(f"device copy of ncclDevComm reads rank {rank}/{nranks}, "
                               f"expected {self.rank}/{self.nranks}")
        return info

    def calibrate_clock(self, ticks: int = 20_000_000) -> float:
        """Counter frequency in Hz, from spins of ``ticks`` and ``3 * ticks``.

        HIP events also time the host-side launch, so the frequency comes from
        the difference of the two spins, which cancels that fixed cost.
        """
        def spin(n):
            args = _halves(self.out.data_ptr(), n)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            _launch_spin(*args)
            end.record()
            torch.cuda.synchronize()
            return int(self.out[0]), start.elapsed_time(end) * 1e-3

        spin(ticks)
        t1, s1 = spin(ticks)
        t3, s3 = spin(3 * ticks)
        self.tick_hz = (t3 - t1) / (s3 - s1)
        return self.tick_hz

    def read_signals(self):
        _launch_read_signals(*_halves(self.dc.data_ptr(), self.net.data_ptr(),
                                      self.coop.data_ptr(), self.out.data_ptr()))
        torch.cuda.synchronize()
        return self.out[:NUM_SIGNALS].tolist()

    # -- buffers -----------------------------------------------------------

    @property
    def src(self):
        return self.buf[: self.slot]

    @property
    def dst(self):
        return self.buf[self.slot:2 * self.slot]

    def fill(self, nbytes):
        self.src[:nbytes].copy_(pattern(self.rank, nbytes, self.device))
        self.dst.zero_()
        torch.cuda.synchronize()

    # -- launches ----------------------------------------------------------

    def handles(self):
        """The devcomm, GIN, coop and window handles, split for a kernel launch."""
        return _halves(self.dc.data_ptr(), self.net.data_ptr(), self.coop.data_ptr(),
                       self.window.handle)

    def _common(self):
        return self.handles() + _halves(self.out.data_ptr())

    def _elapsed(self, initiator):
        """Ticks between the two stamps in ``out``, on the initiator only."""
        if not initiator:
            return None
        t0, t1 = self.out[:2].tolist()
        return (t1 - t0) & ((1 << 64) - 1)

    def pingpong(self, peer, initiator, nbytes, warmup, iters):
        base = self.received[SIG_DATA]
        _launch_pingpong(*self._common(), fx.Int32(peer), fx.Int32(int(initiator)),
                         *_halves(self.slot, nbytes, base), fx.Int32(warmup), fx.Int32(iters))
        self.received[SIG_DATA] += warmup + iters
        torch.cuda.synchronize()
        return self._elapsed(initiator)

    def stream(self, peer, initiator, nbytes, iters):
        sig = SIG_ACK if initiator else SIG_DATA
        base = self.received[sig]
        _launch_stream(*self._common(), fx.Int32(peer), fx.Int32(int(initiator)),
                       *_halves(self.slot, nbytes, base), fx.Int32(iters))
        self.received[sig] += 1 if initiator else iters
        torch.cuda.synchronize()
        return self._elapsed(initiator)

    def allpairs(self, chunk, nblocks):
        if not 1 <= nblocks <= MAX_BLOCKS:
            raise ValueError(f"nblocks must be in [1, {MAX_BLOCKS}]")
        if chunk * nblocks * self.nranks > self.slot:
            raise ValueError("all-pairs layout does not fit in the destination slot")
        self.bases.copy_(torch.tensor(self.received[SIG_BLOCK0:], dtype=torch.int64))
        _launch_allpairs(*self.handles(), *_halves(self.slot, chunk, self.bases.data_ptr()),
                         nblocks=nblocks)
        for b in range(nblocks):
            self.received[SIG_BLOCK0 + b] += self.nranks - 1
        torch.cuda.synchronize()

    def _lsa(self, kind, peer, initiator, nbytes, *counts):
        vec, blocks = lsa_shape(nbytes)
        self.lsa_bases.copy_(torch.tensor(self.lsa_raised[self.rank] + self.lsa_raised[peer],
                                          dtype=torch.int64))
        args = _halves(self.window.handle, self.buf.data_ptr(), self.lsa_bases.data_ptr(),
                       self.slot, nbytes // blocks, self.lsa_times.data_ptr())
        launch = _LSA[vec][0 if kind == "pingpong" else 1]
        launch(*args, fx.Int32(self.nranks), fx.Int32(self.rank), fx.Int32(peer),
               fx.Int32(int(initiator)), *[fx.Int32(c) for c in counts], blocks=blocks)
        torch.cuda.synchronize()
        return blocks

    def _lsa_elapsed(self, blocks):
        """First CTA start to last CTA end: each CTA copies its own chunk."""
        ts = self.lsa_times.tolist()
        start = min(ts[:blocks])
        end = max(ts[LSA_MAX_BLOCKS:LSA_MAX_BLOCKS + blocks])
        return (end - start) & ((1 << 64) - 1)

    def lsa_pingpong(self, peer, initiator, nbytes, warmup, iters):
        blocks = self._lsa("pingpong", peer, initiator, nbytes, warmup, iters)
        for b in range(blocks):
            self.lsa_raised[self.rank][b] += warmup + iters
            self.lsa_raised[peer][b] += warmup + iters
        return self._lsa_elapsed(blocks) if initiator else None

    def lsa_stream(self, peer, initiator, nbytes, iters):
        blocks = self._lsa("stream", peer, initiator, nbytes, iters)
        sender, receiver = (self.rank, peer) if initiator else (peer, self.rank)
        for b in range(blocks):
            self.lsa_raised[receiver][b] += 1
            self.lsa_raised[sender][b + LSA_MAX_BLOCKS] += 1
        return self._lsa_elapsed(blocks) if initiator else None

    def close(self):
        torch.cuda.synchronize()
        self.dev_comm.close()
        self.window.close()
        self.comm.destroy()


# ---------------------------------------------------------------------------
# Process launcher
# ---------------------------------------------------------------------------

def _worker(fn, rank, nranks, uid, backend, barrier, queue, kwargs, env):
    os.environ.update(env)
    try:
        result = fn(rank, nranks, uid, backend, barrier, **kwargs)
        queue.put((rank, "ok", result))
    except GinUnavailable as e:
        queue.put((rank, "unavailable", str(e)))
    except BaseException:  # noqa: BLE001 -- report every failure to the parent
        queue.put((rank, "error", traceback.format_exc()))
        barrier.abort()


def _share_unique_id(nodes, node_rank, uid_file, timeout):
    """Node 0 makes the unique id and publishes it in ``uid_file``; the others read it."""
    if nodes == 1:
        return nccl.get_unique_id()
    if not uid_file:
        raise ValueError("a run over several nodes needs uid_file on a shared filesystem")
    if node_rank == 0:
        uid = nccl.get_unique_id()
        tmp = f"{uid_file}.{os.getpid()}.tmp"
        # O_EXCL does not follow a symlink planted at tmp; 0600 keeps the id
        # (bootstrap magic and root address) from other users.
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(bytes(uid))
        # link, unlike replace, fails on an existing file: one left by an
        # earlier run would hand the other nodes a stale id.
        try:
            os.link(tmp, uid_file)
        except FileExistsError:
            raise FileExistsError(f"{uid_file} exists, perhaps from an earlier run; remove it "
                                  "or pass a new path") from None
        finally:
            os.unlink(tmp)
        return uid
    deadline = time.monotonic() + timeout
    while not os.path.exists(uid_file):
        if time.monotonic() > deadline:
            raise TimeoutError(f"no unique id in {uid_file} after {timeout:.0f} s")
        time.sleep(0.2)
    with open(uid_file, "rb") as f:
        return nccl.UniqueId.from_bytes(f.read())


def run_ranks(fn, nranks: int, backend: str | None, timeout: float = 600.0, env=None,
              nodes: int = 1, node_rank: int = 0, uid_file: str | None = None,
              rank_env=None, **kwargs):
    """Run ``fn(rank, nranks, uid, backend, barrier, **kwargs)`` on this node's GPUs.

    ``nranks`` is the world size; this node runs ``nranks // nodes`` of them,
    starting at ``node_rank * nranks // nodes``. With several nodes, node 0
    writes the unique id to ``uid_file`` (on a shared filesystem; it must not
    exist yet) and removes it at the end; the other nodes wait for it.
    ``barrier`` spans this node's ranks only.

    ``backend`` None leaves NCCL_GIN_TYPE unset, so each communicator gets
    every backend that reaches all of its ranks. ``rank_env(rank)`` returns
    extra environment for one rank, set before it creates a communicator
    (e.g. NCCL_HOSTID).

    Returns ``{rank: (status, result)}`` for this node's ranks, with status
    ``ok``, ``unavailable`` (the backend did not come up) or ``error`` (result
    is the traceback).
    """
    if nranks % nodes:
        raise ValueError(f"{nranks} ranks do not split evenly over {nodes} nodes")
    if backend is None or BACKENDS[backend] is None:
        os.environ.pop("NCCL_GIN_TYPE", None)
    else:
        os.environ["NCCL_GIN_TYPE"] = str(BACKENDS[backend])
    # The device API needs symmetric windows, which need cuMem; RCCL only
    # auto-enables cuMem on gfx1250.
    os.environ.setdefault("NCCL_CUMEM_ENABLE", "1")
    for k, v in (env or {}).items():
        os.environ[k] = str(v)
    uid = _share_unique_id(nodes, node_rank, uid_file, timeout)
    local = nranks // nodes
    ranks = range(node_rank * local, (node_rank + 1) * local)
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(local)
    queue = ctx.Queue()
    procs = [ctx.Process(target=_worker,
                         args=(fn, r, nranks, uid, backend, barrier, queue, kwargs,
                               {k: str(v) for k, v in (rank_env(r) if rank_env else {}).items()}))
             for r in ranks]
    for p in procs:
        p.start()
    results = {}
    deadline = time.monotonic() + timeout
    try:
        for _ in ranks:
            rank, status, result = queue.get(timeout=max(0, deadline - time.monotonic()))
            results[rank] = (status, result)
    except Exception:  # noqa: BLE001 -- queue.Empty: a rank hung
        for r in ranks:
            results.setdefault(r, ("error", f"rank {r}: no result within {timeout:.0f} s"))
    for p in procs:
        p.join(timeout=10)
        if p.is_alive():
            p.kill()
    if nodes > 1 and node_rank == 0:
        os.unlink(uid_file)
    return results
