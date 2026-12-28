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
import socket
import threading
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
# "armed" is Anvil SDMA with pre-armed puts (gfx1250 only; see GinRank.open_armed).
BACKENDS = {"proxy": 2, "sdma": 7, "armed": 7, "lsa": None}

# Depth of an armed channel: the most puts posted and not yet complete. A
# launch posts all its puts before it sends any, so this caps one launch.
ARMED_DEPTH = 4096
# Largest armed put (NCCL_GIN_ANVIL_ARMED_MAX_BYTES): RCCL refuses a larger
# or empty one, and a refused post would leave both ranks waiting for it.
ARMED_MAX_BYTES = 128 << 20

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


def _armed_post(net, ch, win, slot, nbytes):
    """Post this rank's src slot to the channel peer's dst slot, then SIG_DATA there."""
    return ops.gin_armed_post(net, ch, win, slot, win, fx.Uint64(0), nbytes, fx.Uint32(SIG_DATA))


@flyc.kernel
def k_armed_pingpong(dc_lo: fx.Int32, dc_hi: fx.Int32, net_lo: fx.Int32, net_hi: fx.Int32,
                     coop_lo: fx.Int32, coop_hi: fx.Int32, win_lo: fx.Int32, win_hi: fx.Int32,
                     out_lo: fx.Int32, out_hi: fx.Int32, ch_lo: fx.Int32, ch_hi: fx.Int32,
                     initiator: fx.Int32, slot_lo: fx.Int32, slot_hi: fx.Int32,
                     nbytes_lo: fx.Int32, nbytes_hi: fx.Int32, base_lo: fx.Int32,
                     base_hi: fx.Int32, last_lo: fx.Int32, last_hi: fx.Int32,
                     warmup: fx.Int32, iters: fx.Int32):
    """k_pingpong over an armed channel: every put of the launch is posted first, so a
    turn is one trigger store. Ends once its last put (sequence ``last``) is complete."""
    dc, net, coop = _setup(dc_lo, dc_hi, net_lo, net_hi, coop_lo, coop_hi)
    win = ops.recombine(win_lo, win_hi)
    out = ops.recombine(out_lo, out_hi)
    ch = ops.recombine(ch_lo, ch_hi)
    slot = fx.Uint64(ops.recombine(slot_lo, slot_hi))
    nbytes = fx.Uint64(ops.recombine(nbytes_lo, nbytes_hi))
    base = fx.Uint64(ops.recombine(base_lo, base_hi))
    last = fx.Uint64(ops.recombine(last_lo, last_hi))
    for i in fx.range(warmup + iters):
        _armed_post(net, ch, win, slot, nbytes)
    if initiator != 0:
        for i in fx.range(warmup + iters):
            if i == warmup:
                _store_u64(out, 0, _clock())
            ops.gin_armed_send(ch)
            _wait(net, coop, SIG_DATA, base + _u64(i) + 1)
        _store_u64(out, 1, _clock())
    else:
        for i in fx.range(warmup + iters):
            _wait(net, coop, SIG_DATA, base + _u64(i) + 1)
            ops.gin_armed_send(ch)
    done = ops.gin_armed_done(ch, last)
    while done == 0:
        done = ops.gin_armed_done(ch, last)


@flyc.kernel
def k_armed_stream(dc_lo: fx.Int32, dc_hi: fx.Int32, net_lo: fx.Int32, net_hi: fx.Int32,
                   coop_lo: fx.Int32, coop_hi: fx.Int32, win_lo: fx.Int32, win_hi: fx.Int32,
                   out_lo: fx.Int32, out_hi: fx.Int32, ch_lo: fx.Int32, ch_hi: fx.Int32,
                   peer: fx.Int32, initiator: fx.Int32, slot_lo: fx.Int32, slot_hi: fx.Int32,
                   nbytes_lo: fx.Int32, nbytes_hi: fx.Int32, base_lo: fx.Int32,
                   base_hi: fx.Int32, last_lo: fx.Int32, last_hi: fx.Int32, iters: fx.Int32):
    """k_stream over an armed channel: the ``iters`` puts are posted before the clock
    starts, then sent back to back; the receiver acks the last as before."""
    dc, net, coop = _setup(dc_lo, dc_hi, net_lo, net_hi, coop_lo, coop_hi)
    win = ops.recombine(win_lo, win_hi)
    out = ops.recombine(out_lo, out_hi)
    ch = ops.recombine(ch_lo, ch_hi)
    slot = fx.Uint64(ops.recombine(slot_lo, slot_hi))
    nbytes = fx.Uint64(ops.recombine(nbytes_lo, nbytes_hi))
    base = fx.Uint64(ops.recombine(base_lo, base_hi))
    last = fx.Uint64(ops.recombine(last_lo, last_hi))
    team = _world(dc)
    if initiator != 0:
        for i in fx.range(iters):
            _armed_post(net, ch, win, slot, nbytes)
        t0 = _clock()
        for i in fx.range(iters):
            ops.gin_armed_send(ch)
        _wait(net, coop, SIG_ACK, base + 1)
        t1 = _clock()
        _store_u64(out, 0, t0)
        _store_u64(out, 1, t1)
        done = ops.gin_armed_done(ch, last)
        while done == 0:
            done = ops.gin_armed_done(ch, last)
    else:
        _wait(net, coop, SIG_DATA, base + _u64(iters))
        _signal(net, team, peer, SIG_ACK, coop)
    ops.gin_flush(net, coop, fx.Int32(MO_ACQUIRE))


# How k_exchange sends a round: gin.put to each peer, or armed puts sent one
# channel at a time, with one gin_armed_send_many, or with one group send.
EX_PUT, EX_SEND, EX_MANY, EX_GROUP = 0, 1, 2, 3


def _miss(out):
    """Count one armed return value that differs from the expected one (``out[2]``)."""
    _store_u64(out, 2, _load_u64(out, 2) + 1)


@flyc.kernel
def k_exchange(dc_lo: fx.Int32, dc_hi: fx.Int32, net_lo: fx.Int32, net_hi: fx.Int32,
               coop_lo: fx.Int32, coop_hi: fx.Int32, win_lo: fx.Int32, win_hi: fx.Int32,
               out_lo: fx.Int32, out_hi: fx.Int32, mode: fx.Int32, chans_lo: fx.Int32,
               chans_hi: fx.Int32, seqs_lo: fx.Int32, seqs_hi: fx.Int32, group_lo: fx.Int32,
               group_hi: fx.Int32, slot_lo: fx.Int32, slot_hi: fx.Int32, nbytes_lo: fx.Int32,
               nbytes_hi: fx.Int32, base_lo: fx.Int32, base_hi: fx.Int32, last_lo: fx.Int32,
               last_hi: fx.Int32, warmup: fx.Int32, iters: fx.Int32):
    """Exchange rounds: in each, every rank puts ``nbytes`` to every other rank and
    waits for its n - 1 puts. The put to rank d reads src chunk d and lands in sub-slot
    ``rank`` of d's dst slot, then raises SIG_DATA there. Rank 0 times ``iters`` rounds
    after ``warmup``.

    The armed modes post every put of the launch first. ``chans[k - 1]`` is the
    channel to rank ``(rank + k) % n``; in EX_GROUP the kernel fills it with the
    group's members, which go to the peers in the same order. The launch ends
    once each channel's last put (sequence ``last``) is complete.

    ``out[2]`` counts the armed return values that differ from what the rules
    give: each post's and send's sequence number, SendMany's count and its
    round-0 ``seqs``, each group round, Done before any send, and the member
    past the last."""
    dc, net, coop = _setup(dc_lo, dc_hi, net_lo, net_hi, coop_lo, coop_hi)
    win = ops.recombine(win_lo, win_hi)
    out = ops.recombine(out_lo, out_hi)
    chans = ops.recombine(chans_lo, chans_hi)
    seqs = ops.recombine(seqs_lo, seqs_hi)
    group = ops.recombine(group_lo, group_hi)
    slot = fx.Uint64(ops.recombine(slot_lo, slot_hi))
    nbytes = fx.Uint64(ops.recombine(nbytes_lo, nbytes_hi))
    base = fx.Uint64(ops.recombine(base_lo, base_hi))
    last = fx.Uint64(ops.recombine(last_lo, last_hi))
    team = _world(dc)
    n, r, _ = team
    dst = slot + nbytes * _u64(r)
    first = last - _u64(warmup + iters)      # sequence number before this launch's puts
    _store_u64(out, 2, 0)
    if mode == EX_GROUP:
        for k in fx.range(fx.Int32(1), n):
            _store_lsa_time(chans, k - 1, ops.gin_armed_group_channel(group, k - 1))
        if ops.gin_armed_group_channel(group, n - 1) != 0:
            _miss(out)
    if mode != EX_PUT:
        for i in fx.range(warmup + iters):
            for k in fx.range(fx.Int32(1), n):
                seq = ops.gin_armed_post(net, _load_u64(chans, k - 1), win, dst, win,
                                         nbytes * _u64((r + k) % n), nbytes, fx.Uint32(SIG_DATA))
                if seq != first + _u64(i) + 1:
                    _miss(out)
        for k in fx.range(fx.Int32(1), n):
            if ops.gin_armed_done(_load_u64(chans, k - 1), last) != 0:
                _miss(out)
    for i in fx.range(warmup + iters):
        if i == warmup:
            _store_u64(out, 0, _clock())
        want = first + _u64(i) + 1
        if mode == EX_PUT:
            for k in fx.range(fx.Int32(1), n):
                _put(net, team, (r + k) % n, win, dst, nbytes * _u64((r + k) % n), nbytes,
                     SIG_DATA, coop)
        if mode == EX_SEND:
            for k in fx.range(fx.Int32(1), n):
                if ops.gin_armed_send(_load_u64(chans, k - 1)) != want:
                    _miss(out)
        if mode == EX_MANY:
            if i == 0:
                if ops.gin_armed_send_many(chans, n - 1, seqs) != n - 1:
                    _miss(out)
            else:
                if ops.gin_armed_send_many(chans, n - 1, fx.Uint64(0)) != n - 1:
                    _miss(out)
        if mode == EX_GROUP:
            if ops.gin_armed_group_send(group) != want:
                _miss(out)
        _wait(net, coop, SIG_DATA, base + _u64(n - 1) * (_u64(i) + 1))
    _store_u64(out, 1, _clock())
    if mode == EX_MANY:
        for k in fx.range(fx.Int32(1), n):
            if _load_u64(seqs, k - 1) != first + 1:
                _miss(out)
    if mode != EX_PUT:
        for k in fx.range(fx.Int32(1), n):
            ch = _load_u64(chans, k - 1)
            done = ops.gin_armed_done(ch, last)
            while done == 0:
                done = ops.gin_armed_done(ch, last)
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
def _launch_armed_pingpong(a0: fx.Int32, a1: fx.Int32, a2: fx.Int32, a3: fx.Int32, a4: fx.Int32,
                           a5: fx.Int32, a6: fx.Int32, a7: fx.Int32, a8: fx.Int32, a9: fx.Int32,
                           c0: fx.Int32, c1: fx.Int32, initiator: fx.Int32, s0: fx.Int32,
                           s1: fx.Int32, n0: fx.Int32, n1: fx.Int32, b0: fx.Int32, b1: fx.Int32,
                           l0: fx.Int32, l1: fx.Int32, warmup: fx.Int32, iters: fx.Int32,
                           stream: fx.Stream = fx.Stream(None)):
    k_armed_pingpong(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, c0, c1, initiator,
                     s0, s1, n0, n1, b0, b1, l0, l1, warmup, iters).launch(
        grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


@flyc.jit
def _launch_armed_stream(a0: fx.Int32, a1: fx.Int32, a2: fx.Int32, a3: fx.Int32, a4: fx.Int32,
                         a5: fx.Int32, a6: fx.Int32, a7: fx.Int32, a8: fx.Int32, a9: fx.Int32,
                         c0: fx.Int32, c1: fx.Int32, peer: fx.Int32, initiator: fx.Int32,
                         s0: fx.Int32, s1: fx.Int32, n0: fx.Int32, n1: fx.Int32, b0: fx.Int32,
                         b1: fx.Int32, l0: fx.Int32, l1: fx.Int32, iters: fx.Int32,
                         stream: fx.Stream = fx.Stream(None)):
    k_armed_stream(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, c0, c1, peer, initiator,
                   s0, s1, n0, n1, b0, b1, l0, l1, iters).launch(
        grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


@flyc.jit
def _launch_exchange(a0: fx.Int32, a1: fx.Int32, a2: fx.Int32, a3: fx.Int32, a4: fx.Int32,
                     a5: fx.Int32, a6: fx.Int32, a7: fx.Int32, a8: fx.Int32, a9: fx.Int32,
                     mode: fx.Int32, c0: fx.Int32, c1: fx.Int32, q0: fx.Int32, q1: fx.Int32,
                     g0: fx.Int32, g1: fx.Int32, s0: fx.Int32, s1: fx.Int32, n0: fx.Int32,
                     n1: fx.Int32, b0: fx.Int32, b1: fx.Int32, l0: fx.Int32, l1: fx.Int32,
                     warmup: fx.Int32, iters: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    k_exchange(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, mode, c0, c1, q0, q1, g0, g1,
               s0, s1, n0, n1, b0, b1, l0, l1, warmup, iters).launch(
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


# GIN_HOST_OPS=1: build, zero and compare tensors on the host, for GPUs torch has no kernels for.
HOST_OPS = os.environ.get("GIN_HOST_OPS", "0") == "1"


def work_device(device):
    """Where to build and compare tensors: ``device``, or the host under GIN_HOST_OPS."""
    return torch.device("cpu") if HOST_OPS else device


def on_host(t: torch.Tensor) -> torch.Tensor:
    """``t`` where comparisons run: a host copy under GIN_HOST_OPS."""
    return t.cpu() if HOST_OPS else t


def zeros(n, dtype, device) -> torch.Tensor:
    return torch.zeros(n, dtype=dtype, device=work_device(device)).to(device)


def zero_(t: torch.Tensor) -> None:
    if HOST_OPS:
        t.copy_(torch.zeros(t.shape, dtype=t.dtype))
    else:
        t.zero_()


def pattern(rank: int, nbytes: int, device) -> torch.Tensor:
    """Per-rank byte pattern from a hash of the offset, so a misplaced copy shows up."""
    i = torch.arange(nbytes, dtype=torch.int64, device=work_device(device))
    x = (i * 0x9E3779B1) & 0xFFFFFFFF
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x = x ^ (x >> 15)
    return ((x + rank * 29 + 1) & 0xFF).to(torch.uint8)


def devcomm_to_device(dev_comm, device):
    """A device copy of ``dev_comm``'s ncclDevComm, and nccl4py's size of that struct."""
    nbytes = _nccl_bindings.dev_comm_dtype.itemsize
    host = bytearray(ctypes.string_at(dev_comm.ptr, nbytes))
    return torch.frombuffer(host, dtype=torch.uint8).to(device), nbytes


def probe_devcomm(out, dc, host_devcomm_bytes):
    """What the GPU reads from the device copy ``dc`` (k_probe, results into ``out``). Raises if
    ncclGin_C outgrows NET_BYTES or nccl4py's copy is shorter than RCCL's ncclDevComm."""
    _launch_probe(*_halves(out.data_ptr(), dc.data_ptr()))
    torch.cuda.synchronize()
    gin_bytes, devcomm_bytes, rank, nranks, lsa_size, mask, _ = out[:7].tolist()
    if gin_bytes > NET_BYTES:
        raise RuntimeError(f"ncclGin_C is {gin_bytes} B; raise NET_BYTES ({NET_BYTES})")
    if devcomm_bytes > host_devcomm_bytes:
        raise RuntimeError(f"nccl4py's ncclDevComm is {host_devcomm_bytes} B but RCCL's is "
                           f"{devcomm_bytes} B; the device copy would be truncated")
    return dict(gin_bytes=gin_bytes, devcomm_bytes=devcomm_bytes, rank=rank, nranks=nranks,
                lsa_size=lsa_size, mask=mask, host_devcomm_bytes=host_devcomm_bytes)


def human(n):
    """A byte count as B, KiB, MiB or GiB."""
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:g} {unit}"
        n /= 1024


def run_meta():
    """Where a benchmark ran and with what, for the examples' ``--out`` JSON."""
    return dict(host=socket.gethostname(), gpu=torch.cuda.get_device_name(0),
                arch=torch.cuda.get_device_properties(0).gcnArchName,
                rccl=str(nccl.get_version().libnccl), hip=torch.version.hip,
                torch=torch.__version__,
                env={k: v for k, v in os.environ.items()
                     if k.startswith(("NCCL_", "RCCL_", "HSA_"))})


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
        zero_(self.buf[2 * slot_bytes:])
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

        self.dc, nbytes = devcomm_to_device(self.dev_comm, self.device)
        self.net = zeros(MAX_BLOCKS * NET_BYTES, torch.uint8, self.device)
        self.coop = zeros(MAX_BLOCKS * COOP_BYTES, torch.uint8, self.device)
        self.out = zeros(64, torch.int64, self.device)
        self.bases = zeros(MAX_BLOCKS, torch.int64, self.device)
        self.received = [0] * NUM_SIGNALS
        # Per rank: how many times each of its LSA flags was raised, data
        # flags then ack flags. Both sides of a pair keep both ranks' counts.
        self.lsa_raised = {r: [0] * (2 * LSA_MAX_BLOCKS) for r in range(nranks)}
        self.lsa_bases = zeros(4 * LSA_MAX_BLOCKS, torch.int64, self.device)
        # Per-CTA start ticks, then per-CTA end ticks.
        self.lsa_times = zeros(2 * LSA_MAX_BLOCKS, torch.int64, self.device)
        # Armed channels by peer, and how many puts each has posted so far.
        self.armed, self.armed_posted = {}, {}
        # k_exchange: the armed group, its puts per member so far, and the
        # device array of channel addresses, one per peer in exchange order.
        self.armed_group, self.armed_group_posted = None, 0
        self.armed_chans = zeros(max(1, nranks - 1), torch.int64, self.device)
        # SendMany's sequence numbers in round 0, and how many armed return
        # values in k_exchange differed from the expected ones, in all.
        self.armed_seqs = zeros(max(1, nranks - 1), torch.int64, self.device)
        self.armed_misses = 0
        torch.cuda.synchronize()
        self.probe = self._probe(nbytes)
        self.tick_hz = None

    # -- checks ------------------------------------------------------------

    def _probe(self, host_devcomm_bytes):
        info = probe_devcomm(self.out, self.dc, host_devcomm_bytes)
        if (info["rank"], info["nranks"]) != (self.rank, self.nranks):
            raise RuntimeError(f"device copy of ncclDevComm reads rank {info['rank']}/"
                               f"{info['nranks']}, expected {self.rank}/{self.nranks}")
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
        zero_(self.dst)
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

    # -- armed puts (gfx1250) ----------------------------------------------

    def open_armed(self, peer):
        """An armed channel to ``peer``; GinUnavailable where RCCL refuses one, or where
        the loaded librccl has no armed puts (RuntimeError)."""
        try:
            self.armed[peer] = rccl_fly.ArmedChannel(self.comm, peer, ARMED_DEPTH)
        except (_nccl_bindings.NCCLError, RuntimeError) as e:
            raise GinUnavailable(f"rank {self.rank}: no armed channel to rank {peer} ({e}); armed "
                                 "puts need a gfx1250 GPU and the GIN Anvil SDMA backend") from e
        self.armed_posted[peer] = 0

    @staticmethod
    def armed_check(nbytes, posts):
        """Raise ValueError unless an armed launch can post ``posts`` puts of ``nbytes``:
        a post RCCL refuses would leave both ranks waiting for it. Every rank checks
        the same arguments, so all of them stop."""
        if not 0 < nbytes <= ARMED_MAX_BYTES:
            raise ValueError(f"armed puts are 1 to {ARMED_MAX_BYTES} bytes, not {nbytes}")
        if not 1 <= posts <= ARMED_DEPTH:
            raise ValueError(f"{posts} armed puts in one launch; 1 to {ARMED_DEPTH}")

    def _armed_launch(self, peer, posts):
        """Channel halves for a launch that posts ``posts`` puts to ``peer``."""
        self.armed_posted[peer] += posts
        return _halves(self.armed[peer].ptr)

    def armed_pingpong(self, peer, initiator, nbytes, warmup, iters):
        self.armed_check(nbytes, warmup + iters)
        base = self.received[SIG_DATA]
        ch = self._armed_launch(peer, warmup + iters)
        _launch_armed_pingpong(*self._common(), *ch, fx.Int32(int(initiator)),
                               *_halves(self.slot, nbytes, base, self.armed_posted[peer]),
                               fx.Int32(warmup), fx.Int32(iters))
        self.received[SIG_DATA] += warmup + iters
        torch.cuda.synchronize()
        return self._elapsed(initiator)

    def armed_stream(self, peer, initiator, nbytes, iters):
        self.armed_check(nbytes, iters)     # the initiator's posts, on both ranks
        sig = SIG_ACK if initiator else SIG_DATA
        base = self.received[sig]
        ch = self._armed_launch(peer, iters if initiator else 0)
        _launch_armed_stream(*self._common(), *ch, fx.Int32(peer), fx.Int32(int(initiator)),
                             *_halves(self.slot, nbytes, base, self.armed_posted[peer]),
                             fx.Int32(iters))
        self.received[sig] += 1 if initiator else iters
        torch.cuda.synchronize()
        return self._elapsed(initiator)

    def exchange_peers(self):
        """The order k_exchange sends in: rank + 1, rank + 2, ... (mod nranks)."""
        return [(self.rank + k) % self.nranks for k in range(1, self.nranks)]

    def open_armed_group(self, peers):
        """An armed group to ``peers`` (member i to peers[i]); GinUnavailable where RCCL
        refuses one."""
        try:
            self.armed_group = rccl_fly.ArmedGroup(self.comm, peers, ARMED_DEPTH)
        except (_nccl_bindings.NCCLError, RuntimeError) as e:
            raise GinUnavailable(f"rank {self.rank}: no armed group to ranks {peers} ({e}); armed "
                                 "puts need a gfx1250 GPU and the GIN Anvil SDMA backend, and "
                                 "one SDMA queue per member") from e
        self.armed_group_posted = 0

    @staticmethod
    def exchange_key(sender, dest, nranks):
        """Pattern key of the chunk ``sender`` puts to ``dest`` in k_exchange, so data that
        reaches the wrong peer, or comes from the wrong chunk, shows up."""
        return sender * nranks + dest

    def fill_exchange(self, nbytes):
        """src chunk d = what this rank puts to rank d in k_exchange; dst zeroed."""
        for d in self.exchange_peers():
            key = self.exchange_key(self.rank, d, self.nranks)
            self.src[d * nbytes:(d + 1) * nbytes].copy_(pattern(key, nbytes, self.device))
        zero_(self.dst)
        torch.cuda.synchronize()

    def exchange(self, mode, nbytes, warmup, iters):
        """``warmup + iters`` k_exchange rounds of ``nbytes`` per peer; ticks on rank 0.

        EX_SEND and EX_MANY use the channels open_armed opened to every peer,
        EX_GROUP the group from open_armed_group, EX_PUT neither. Armed return
        values that differ from the expected ones add to ``armed_misses``."""
        if self.nranks * nbytes > self.slot:
            raise ValueError("exchange layout does not fit in the src and dst slots")
        peers, rounds = self.exchange_peers(), warmup + iters
        if rounds < 1:
            raise ValueError("an exchange needs at least one round")
        chans, group, last = 0, 0, 0
        if mode != EX_PUT:
            self.armed_check(nbytes, rounds)
            chans = self.armed_chans.data_ptr()
            if mode == EX_GROUP:
                group = self.armed_group.ptr
                self.armed_group_posted += rounds
                last = self.armed_group_posted
            else:
                # One `last` serves every channel only while their post counts match.
                if len({self.armed_posted[p] for p in peers}) != 1:
                    raise ValueError("the channels have different post counts, and one "
                                     "exchange waits for the same sequence number on each")
                self.armed_chans.copy_(torch.tensor([self.armed[p].ptr for p in peers],
                                                    dtype=torch.int64))
                for p in peers:
                    self.armed_posted[p] += rounds
                last = self.armed_posted[peers[0]]
        base = self.received[SIG_DATA]
        _launch_exchange(*self._common(), fx.Int32(mode),
                         *_halves(chans, self.armed_seqs.data_ptr(), group),
                         *_halves(self.slot, nbytes, base, last),
                         fx.Int32(warmup), fx.Int32(iters))
        self.received[SIG_DATA] += len(peers) * rounds
        torch.cuda.synchronize()
        self.armed_misses += int(self.out[2])
        return self._elapsed(self.rank == 0)

    def close_armed(self):
        """Give back this rank's armed channels and group; waits for no other rank."""
        if self.armed_group is not None:
            self.armed_group.close()
        for ch in self.armed.values():
            ch.close()

    def close(self):
        """Every rank must call this: comm.destroy() waits for the other ranks on the host."""
        torch.cuda.synchronize()
        self.close_armed()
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
        # RCCL can refuse one rank alone (e.g. no free SDMA queue): the others must not wait at a barrier.
        barrier.abort()
    except BaseException:  # noqa: BLE001 -- report every failure to the parent
        queue.put((rank, "error", traceback.format_exc()))
        barrier.abort()


class _Rendezvous(threading.Thread):
    """Node 0's TCP service: ``UID <run>`` -> that run's unique id; ``BAR <run> <round>`` -> GO
    once every node has asked; ``ABORT <run>`` -> that run's held and later BARs get ABORT.
    Runs are numbered in launch order, the same on every node."""

    def __init__(self, port, nodes):
        super().__init__(daemon=True)
        self.nodes = nodes
        self.sock = socket.create_server(("", port), backlog=1024)
        self.lock = threading.Lock()
        self.uids = {}
        self.uid_waiters = {}
        self.rounds = {}
        self.aborted = set()

    def publish(self, run, uid):
        with self.lock:
            self.uids[run] = bytes(uid)
            waiters = self.uid_waiters.pop(run, [])
        for conn in waiters:
            self._reply(conn, self.uids[run])

    @staticmethod
    def _reply(conn, payload):
        try:
            conn.sendall(len(payload).to_bytes(4, "little") + payload)
        except OSError:
            pass  # the client gave up; it reports its own timeout
        finally:
            conn.close()

    def run(self):
        while True:
            conn, _ = self.sock.accept()
            conn.settimeout(10)
            try:
                kind, *args = _recv_line(conn).split()
                args = [int(a) for a in args]
                if (kind, len(args)) not in (("UID", 1), ("BAR", 2), ("ABORT", 1)):
                    raise ValueError(kind)
            except (OSError, ValueError):
                conn.close()    # not one of ours; the service must outlive it
                continue
            conn.settimeout(None)
            release = []
            with self.lock:
                if kind == "UID":
                    if args[0] in self.uids:
                        release = [(conn, self.uids[args[0]])]
                    else:
                        self.uid_waiters.setdefault(args[0], []).append(conn)
                elif kind == "ABORT":
                    self.aborted.add(args[0])
                    release = [(conn, b"OK")]
                    for key in [k for k in self.rounds if k[0] == args[0]]:
                        release += [(c, b"ABORT") for c in self.rounds.pop(key)]
                elif args[0] in self.aborted:
                    release = [(conn, b"ABORT")]
                else:
                    waiting = self.rounds.setdefault(tuple(args), [])
                    waiting.append(conn)
                    if len(waiting) == self.nodes:
                        release = [(c, b"GO") for c in self.rounds.pop(tuple(args))]
            for c, payload in release:
                self._reply(c, payload)


def _recv_line(conn):
    data = b""
    while not data.endswith(b"\n"):
        chunk = conn.recv(256)
        if not chunk:
            raise OSError("rendezvous connection closed mid-request")
        data += chunk
    return data.decode()


def _request(addr, line, timeout):
    """Send ``line`` to node 0's rendezvous and return the reply, retrying until it is up."""
    host, port = addr.rsplit(":", 1)
    deadline = time.monotonic() + timeout
    while True:
        try:
            conn = socket.create_connection((host, int(port)), timeout=10)
            break
        except OSError:
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"rendezvous {addr} not reachable within {timeout:.0f} s") from None
            time.sleep(0.5)
    # Connected: the request is sent once. Resending a BAR would count this node twice.
    with conn:
        conn.settimeout(max(1.0, deadline - time.monotonic()))
        conn.sendall(f"{line}\n".encode())
        size = int.from_bytes(_recv_exact(conn, 4), "little")
        return _recv_exact(conn, size)


def _recv_exact(conn, n):
    data = b""
    while len(data) < n:
        chunk = conn.recv(n - len(data))
        if not chunk:
            raise OSError("rendezvous connection closed early")
        data += chunk
    return data


_server = None
_runs = 0


class NodesBarrier:
    """This node's barrier, extended over every node: the node's first rank asks the rendezvous."""

    def __init__(self, local, addr, run, leader, timeout):
        self.local, self.addr, self.run = local, addr, run
        self.leader, self.timeout, self.round = leader, timeout, 0

    def wait(self):
        self.local.wait()
        if self.leader:
            reply = _request(self.addr, f"BAR {self.run} {self.round}", self.timeout)
            if reply != b"GO":
                self.local.abort()
                raise threading.BrokenBarrierError(f"run {self.run}: a rank on another node failed")
        self.round += 1
        self.local.wait()

    def abort(self):
        """Break this node's barrier, and every node's through the rendezvous."""
        self.local.abort()
        try:
            _request(self.addr, f"ABORT {self.run}", min(self.timeout, 10))
        except OSError:
            pass  # best effort: the other nodes then stop at their --timeout


def _share_unique_id(nodes, node_rank, rendezvous, run, timeout):
    """Node 0 makes the unique id and serves it to the other nodes."""
    global _server
    if nodes == 1:
        return nccl.get_unique_id()
    if not rendezvous:
        raise ValueError("a run over several nodes needs rendezvous=HOST:PORT (node 0's address)")
    if node_rank == 0:
        if _server is None:
            _server = _Rendezvous(int(rendezvous.rsplit(":", 1)[1]), nodes)
            _server.start()
        uid = nccl.get_unique_id()
        _server.publish(run, uid)
        return uid
    return nccl.UniqueId.from_bytes(_request(rendezvous, f"UID {run}", timeout))


def add_node_args(ap):
    """Command-line options for a run over several nodes (one launcher per node)."""
    ap.add_argument("--nodes", type=int, default=1)
    ap.add_argument("--node-rank", type=int, default=0)
    ap.add_argument("--rendezvous", default=None, metavar="HOST:PORT",
                    help="node 0's address and a free TCP port, when --nodes > 1")


def node_kwargs(args):
    return dict(nodes=args.nodes, node_rank=args.node_rank, rendezvous=args.rendezvous)


def run_ranks(fn, nranks: int, backend: str | None, timeout: float = 600.0, env=None,
              nodes: int = 1, node_rank: int = 0, rendezvous: str | None = None,
              rank_env=None, **kwargs):
    """Run ``fn(rank, nranks, uid, backend, barrier, **kwargs)`` on this node's GPUs.

    ``nranks`` is the world size; this node runs ``nranks // nodes`` of them,
    starting at ``node_rank * nranks // nodes``. With several nodes, every node
    runs the same sequence of ``run_ranks`` calls; node 0 serves each call's
    unique id at ``rendezvous`` (HOST:PORT) and ``barrier`` spans every node.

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
    global _runs
    run, _runs = _runs, _runs + 1
    uid = _share_unique_id(nodes, node_rank, rendezvous, run, timeout)
    local = nranks // nodes
    ranks = range(node_rank * local, (node_rank + 1) * local)
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(local)
    queue = ctx.Queue()

    def rank_barrier(r):
        if nodes == 1:
            return barrier
        return NodesBarrier(barrier, rendezvous, run, r == ranks[0], timeout)

    procs = [ctx.Process(target=_worker,
                         args=(fn, r, nranks, uid, backend, rank_barrier(r), queue, kwargs,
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
    return results
