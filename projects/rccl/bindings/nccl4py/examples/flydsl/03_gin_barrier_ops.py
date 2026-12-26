#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""GIN barrier, put_value, counters, skew and soak from FlyDSL kernels.

One process per GPU, on one node or several (``--nodes``, as in 01). For each
backend in ``--backends``:

* every rank puts a chunk to every peer without a signal, then runs the world
  GIN barrier and copies what it received into a snapshot inside the same
  kernel. With the ``Put`` fence the snapshot must be complete. With a
  ``None`` fence, after a flush (``flush``) or not (``race``), how many bytes
  were stale is reported, not checked: a flush only makes the source buffers
  reusable and does not promise the data has landed remotely (``gin.h``);
* ``put_value`` to every peer with ``Inc`` and with ``Add`` signals;
* puts that bump a local counter; the sender waits on it;
* the barrier case with launches skewed by rank;
* a soak that repeats the barrier and put_value cases ``--soak-rounds``
  times, checking every round;
* a control that must fail: a corrupted snapshot byte has to be caught.

Every rank's signal counters must also equal what the host expects.

    python 03_gin_barrier_ops.py --backends sdma --nranks 8
"""

from __future__ import annotations

import argparse
import sys
import time

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx

from gin_harness import (MO_ACQUIRE, SCOPE_DEVICE, SCOPE_THREAD, SIG_DATA, SIGNAL_INC,
                         GinRank, _clock, _halves, _setup, _store_u64, _u64, _wait, _world,
                         add_node_args, node_kwargs, on_host, ops, pattern, run_ranks, zero_,
                         zeros)

MIB = 1 << 20
CHUNKS = [64, 4096, 64 * 1024, MIB, 8 * MIB]     # 64 B is below the SDMA threshold
SIGNAL_ADD = 1
MO_ACQ_REL = 4
FENCE_NONE, FENCE_PUT = 0, 1
SESSION_BYTES = 1024
VALUE_TAG = 0x5EED << 48
SKEW_TICKS = 200_000                    # per rank; 2 ms at the 100 MHz counter
CASES = {"put": (0, FENCE_PUT), "flush": (1, FENCE_NONE), "race": (0, FENCE_NONE)}
UNCHECKED = {"flush": "flush, no fence", "race": "no fence, no flush"}


@flyc.kernel
def k_sizes(out_lo: fx.Int32, out_hi: fx.Int32):
    _store_u64(ops.recombine(out_lo, out_hi), 0, ops.gin_barrier_session_sizeof())


@flyc.kernel
def k_barrier_put(dc_lo: fx.Int32, dc_hi: fx.Int32, net_lo: fx.Int32, net_hi: fx.Int32,
                  coop_lo: fx.Int32, coop_hi: fx.Int32, win_lo: fx.Int32, win_hi: fx.Int32,
                  buf_lo: fx.Int32, buf_hi: fx.Int32, snap_lo: fx.Int32, snap_hi: fx.Int32,
                  sess_lo: fx.Int32, sess_hi: fx.Int32, out_lo: fx.Int32, out_hi: fx.Int32,
                  slot_lo: fx.Int32, slot_hi: fx.Int32, chunk_lo: fx.Int32, chunk_hi: fx.Int32,
                  skew_lo: fx.Int32, skew_hi: fx.Int32, flush: fx.Int32, fence: fx.Int32):
    """Put to every peer, optionally flush, barrier, then snapshot what arrived."""
    dc, net, coop = _setup(dc_lo, dc_hi, net_lo, net_hi, coop_lo, coop_hi)
    win = ops.recombine(win_lo, win_hi)
    buf = fx.Uint64(ops.recombine(buf_lo, buf_hi))
    snap = fx.Uint64(ops.recombine(snap_lo, snap_hi))
    sess = ops.recombine(sess_lo, sess_hi)
    out = fx.Uint64(ops.recombine(out_lo, out_hi))
    slot = fx.Uint64(ops.recombine(slot_lo, slot_hi))
    chunk = fx.Uint64(ops.recombine(chunk_lo, chunk_hi))
    skew = fx.Uint64(ops.recombine(skew_lo, skew_hi))
    n, r, s = _world(dc)
    t0 = _clock()
    t = t0
    while (t - t0) < skew:
        t = _clock()
    for k in fx.range(fx.Int32(1), n):
        ops.gin_put(net, n, r, s, (r + k) % n,
                    win, slot + chunk * _u64(r), win, fx.Uint64(0), chunk,
                    fx.Int32(0), fx.Uint32(0), fx.Int32(SIGNAL_INC), fx.Uint64(0),
                    fx.Int32(0), fx.Uint32(0),
                    coop, fx.Int32(SCOPE_THREAD), fx.Int32(SCOPE_DEVICE))
    if flush != 0:
        ops.gin_flush(net, coop, fx.Int32(MO_ACQUIRE))
    ops.devcomm_world_gin_barrier(dc, out, out + 4)
    sig0 = fx.Uint32(fx.generic_load(ops.as_global_ptr(out), dtype=fx.Int32))
    unused = fx.Uint32(fx.generic_load(ops.as_global_ptr(out + 4), dtype=fx.Int32))
    ops.gin_barrier_init(sess, coop, net, n, r, s, sig0, unused, fx.Uint32(0))
    ops.gin_barrier_sync(sess, coop, fx.Int32(MO_ACQ_REL), fx.Uint32(fence))
    nvec = fx.Int32(fx.Uint32(chunk >> 4))
    for k in fx.range(fx.Int32(1), n):
        off = chunk * _u64((r + k) % n)
        # Last bytes first: they are the last to land.
        for e in fx.range(nvec):
            o = off + (_u64(nvec - 1 - e) << 4)
            v = fx.generic_load(ops.as_global_ptr(buf + slot + o), dtype=fx.Int32, count=4)
            fx.generic_store(ops.as_global_ptr(snap + o), v)
    ops.gin_flush(net, coop, fx.Int32(MO_ACQUIRE))


@flyc.kernel
def k_put_value(dc_lo: fx.Int32, dc_hi: fx.Int32, net_lo: fx.Int32, net_hi: fx.Int32,
                coop_lo: fx.Int32, coop_hi: fx.Int32, win_lo: fx.Int32, win_hi: fx.Int32,
                slot_lo: fx.Int32, slot_hi: fx.Int32, least_lo: fx.Int32, least_hi: fx.Int32,
                add: fx.Int32):
    """8-byte put_value to every peer; ``Add`` adds rank + 1, ``Inc`` adds 1."""
    dc, net, coop = _setup(dc_lo, dc_hi, net_lo, net_hi, coop_lo, coop_hi)
    win = ops.recombine(win_lo, win_hi)
    slot = fx.Uint64(ops.recombine(slot_lo, slot_hi))
    least = fx.Uint64(ops.recombine(least_lo, least_hi))
    n, r, s = _world(dc)
    # add is 0 (Inc, argument unused) or 1 (Add rank + 1).
    op = fx.Int32(SIGNAL_INC) + add * (SIGNAL_ADD - SIGNAL_INC)
    arg = (_u64(r) + 1) * _u64(add)
    for k in fx.range(fx.Int32(1), n):
        ops.gin_put_value(net, n, r, s, (r + k) % n, win, slot + _u64(r) * 8,
                          fx.Uint64(VALUE_TAG) | _u64(r), fx.Uint64(8),
                          fx.Int32(1), fx.Uint32(SIG_DATA), op, arg,
                          coop, fx.Int32(SCOPE_THREAD), fx.Int32(SCOPE_DEVICE))
    _wait(net, coop, SIG_DATA, least)
    ops.gin_flush(net, coop, fx.Int32(MO_ACQUIRE))


@flyc.kernel
def k_counter(dc_lo: fx.Int32, dc_hi: fx.Int32, net_lo: fx.Int32, net_hi: fx.Int32,
              coop_lo: fx.Int32, coop_hi: fx.Int32, win_lo: fx.Int32, win_hi: fx.Int32,
              out_lo: fx.Int32, out_hi: fx.Int32, slot_lo: fx.Int32, slot_hi: fx.Int32,
              chunk_lo: fx.Int32, chunk_hi: fx.Int32, least_lo: fx.Int32, least_hi: fx.Int32):
    """Puts that bump counter 0; wait for all of them, then read it back."""
    dc, net, coop = _setup(dc_lo, dc_hi, net_lo, net_hi, coop_lo, coop_hi)
    win = ops.recombine(win_lo, win_hi)
    out = ops.recombine(out_lo, out_hi)
    slot = fx.Uint64(ops.recombine(slot_lo, slot_hi))
    chunk = fx.Uint64(ops.recombine(chunk_lo, chunk_hi))
    least = fx.Uint64(ops.recombine(least_lo, least_hi))
    n, r, s = _world(dc)
    for k in fx.range(fx.Int32(1), n):
        ops.gin_put(net, n, r, s, (r + k) % n,
                    win, slot + chunk * _u64(r), win, fx.Uint64(0), chunk,
                    fx.Int32(0), fx.Uint32(0), fx.Int32(SIGNAL_INC), fx.Uint64(0),
                    fx.Int32(1), fx.Uint32(0),
                    coop, fx.Int32(SCOPE_THREAD), fx.Int32(SCOPE_DEVICE))
    ops.gin_wait_counter(net, coop, fx.Uint32(0), least, fx.Int32(56), fx.Int32(MO_ACQUIRE))
    _store_u64(out, 0, ops.gin_read_counter(net, fx.Uint32(0), fx.Int32(56),
                                            fx.Int32(MO_ACQUIRE)))
    ops.gin_flush(net, coop, fx.Int32(MO_ACQUIRE))


@flyc.jit
def _launch_sizes(a: fx.Int32, b: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    k_sizes(a, b).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


@flyc.jit
def _launch_barrier_put(a0: fx.Int32, a1: fx.Int32, a2: fx.Int32, a3: fx.Int32, a4: fx.Int32,
                        a5: fx.Int32, a6: fx.Int32, a7: fx.Int32, a8: fx.Int32, a9: fx.Int32,
                        a10: fx.Int32, a11: fx.Int32, a12: fx.Int32, a13: fx.Int32,
                        a14: fx.Int32, a15: fx.Int32, a16: fx.Int32, a17: fx.Int32,
                        a18: fx.Int32, a19: fx.Int32, a20: fx.Int32, a21: fx.Int32,
                        flush: fx.Int32, fence: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    k_barrier_put(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16,
                  a17, a18, a19, a20, a21, flush, fence).launch(
        grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


@flyc.jit
def _launch_put_value(a0: fx.Int32, a1: fx.Int32, a2: fx.Int32, a3: fx.Int32, a4: fx.Int32,
                      a5: fx.Int32, a6: fx.Int32, a7: fx.Int32, a8: fx.Int32, a9: fx.Int32,
                      a10: fx.Int32, a11: fx.Int32, add: fx.Int32,
                      stream: fx.Stream = fx.Stream(None)):
    k_put_value(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, add).launch(
        grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


@flyc.jit
def _launch_counter(a0: fx.Int32, a1: fx.Int32, a2: fx.Int32, a3: fx.Int32, a4: fx.Int32,
                    a5: fx.Int32, a6: fx.Int32, a7: fx.Int32, a8: fx.Int32, a9: fx.Int32,
                    a10: fx.Int32, a11: fx.Int32, a12: fx.Int32, a13: fx.Int32,
                    a14: fx.Int32, a15: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    k_counter(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15).launch(
        grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


class Ops:
    """The checks above on one rank; every method returns a list of failures."""

    def __init__(self, g: GinRank):
        self.g = g
        self.snap = zeros(g.slot, torch.uint8, g.device)
        self.sess = zeros(SESSION_BYTES, torch.uint8, g.device)
        self.counted = 0
        _launch_sizes(*_halves(g.out.data_ptr()))
        torch.cuda.synchronize()
        if int(g.out[0]) > SESSION_BYTES:
            raise RuntimeError(f"ncclGinBarrierSession_C is {int(g.out[0])} B; "
                               f"raise SESSION_BYTES ({SESSION_BYTES})")

    def prepare(self, nbytes):
        """Run on every rank before the step that launches: peers write into dst."""
        self.g.fill(nbytes)
        zero_(self.snap)
        torch.cuda.synchronize()

    def barrier_put(self, chunk, case, skew=0):
        g = self.g
        flush, fence = CASES[case]
        _launch_barrier_put(*g.handles(),
                            *_halves(g.buf.data_ptr(), self.snap.data_ptr(), self.sess.data_ptr(),
                                     g.out.data_ptr(), g.slot, chunk, skew),
                            fx.Int32(flush), fx.Int32(fence))
        torch.cuda.synchronize()
        return self.stale_bytes(chunk)

    def stale_bytes(self, chunk):
        """Bytes of the peers' chunks in the snapshot that differ from their pattern."""
        g = self.g
        stale = 0
        for p in range(g.nranks):
            if p != g.rank:
                got = self.snap[p * chunk:(p + 1) * chunk]
                stale += int((on_host(got) != pattern(p, chunk, g.device)).sum())
        return stale

    def put_value(self, add):
        g = self.g
        others = [p for p in range(g.nranks) if p != g.rank]
        g.received[SIG_DATA] += sum(p + 1 for p in others) if add else len(others)
        _launch_put_value(*g.handles(), *_halves(g.slot, g.received[SIG_DATA]),
                          fx.Int32(int(add)))
        torch.cuda.synchronize()
        got = g.buf[g.slot:g.slot + 8 * g.nranks].view(torch.int64).tolist()
        return [f"put_value from {p}: {got[p]:#x}" for p in others
                if got[p] != VALUE_TAG | p]

    def counter(self, chunk):
        g = self.g
        self.counted += g.nranks - 1
        _launch_counter(*g.handles(), *_halves(g.out.data_ptr(), g.slot, chunk, self.counted))
        torch.cuda.synchronize()
        return self.check_counter(self.counted)

    def check_counter(self, want):
        got = int(self.g.out[0])
        return [f"counter {got} != {want}"] if got != want else []


def rank_main(rank, nranks, uid, backend, barrier, slot, soak_rounds):
    g = GinRank(rank, nranks, uid, slot, backend, world_gin_barriers=1)
    o = Ops(g)
    failures, unchecked = [], {case: {} for case in UNCHECKED}

    def expect(name, ok):
        if not ok:
            failures.append(f"rank {rank}: {name}")

    def step(fn):
        barrier.wait()
        result = fn()
        barrier.wait()
        return result

    chunks = [c for c in CHUNKS if c * nranks <= slot]
    for chunk in chunks:
        o.prepare(chunk)
        stale = step(lambda: o.barrier_put(chunk, "put"))
        expect(f"barrier put {chunk} B: {stale} stale bytes", stale == 0)
        for case in UNCHECKED:
            o.prepare(chunk)
            unchecked[case][chunk] = step(lambda: o.barrier_put(chunk, case))
        o.prepare(chunk)
        stale = step(lambda: o.barrier_put(chunk, "put", skew=rank * SKEW_TICKS))
        expect(f"skewed barrier put {chunk} B: {stale} stale bytes", stale == 0)
        o.prepare(chunk)
        for f in step(lambda: o.counter(chunk)):
            expect(f"counter {chunk} B: {f}", False)
    for add in (False, True):
        o.prepare(8)
        for f in step(lambda: o.put_value(add)):
            expect(f"put_value {'add' if add else 'inc'}: {f}", False)

    # Controls: the checks must catch a corrupted byte and a wrong count.
    chunk = chunks[-1]
    o.prepare(chunk)
    stale = step(lambda: o.barrier_put(chunk, "put"))
    byte = o.snap[(rank + 1) % nranks * chunk:][:1]
    byte.copy_(byte.cpu() ^ 0xFF)
    corrupted = o.stale_bytes(chunk)
    expect(f"control: one corrupted byte counted as {corrupted - stale} stale", corrupted == stale + 1)
    o.prepare(chunk)
    step(lambda: o.counter(chunk))
    expect("control: wrong counter value not detected", bool(o.check_counter(o.counted + 1)))

    t0 = time.monotonic()
    for i in range(soak_rounds):
        chunk = chunks[i % len(chunks)]
        o.prepare(chunk)
        stale = step(lambda: o.barrier_put(chunk, "put"))
        expect(f"soak round {i} barrier put {chunk} B: {stale} stale bytes", stale == 0)
        o.prepare(8)
        for f in step(lambda: o.put_value(i % 2 == 1)):
            expect(f"soak round {i} put_value: {f}", False)
    soak_s = time.monotonic() - t0

    barrier.wait()
    signals = g.read_signals()
    expect(f"signal counters {signals} != expected {g.received}", signals == g.received)
    barrier.wait()
    g.close()
    return dict(failures=failures, unchecked=unchecked, soak_rounds=soak_rounds, soak_s=soak_s)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backends", default="sdma,proxy")
    ap.add_argument("--nranks", type=int, default=min(8, torch.cuda.device_count()))
    ap.add_argument("--slot-mib", type=int, default=64)
    ap.add_argument("--soak-rounds", type=int, default=2000)
    ap.add_argument("--require", action="store_true",
                    help="fail, rather than skip, when a backend does not come up")
    ap.add_argument("--timeout", type=float, default=1800.0)
    add_node_args(ap)
    args = ap.parse_args()
    if args.nranks < 2:
        print("needs at least 2 GPUs")
        return 1

    rc = 0
    for backend in args.backends.split(","):
        print(f"\n===== GIN {backend}: {args.nranks} ranks =====", flush=True)
        res = run_ranks(rank_main, args.nranks, backend, timeout=args.timeout,
                        slot=args.slot_mib * MIB, soak_rounds=args.soak_rounds,
                        **node_kwargs(args))
        statuses = {s for s, _ in res.values()}
        if statuses == {"unavailable"} and not args.require:
            print(f"SKIP: {next(iter(res.values()))[1]}")
            continue
        bad = False
        for rank in sorted(res):
            status, result = res[rank]
            if status != "ok":
                bad = True
                print(f"[rank {rank}] {status.upper()}\n{result}")
                continue
            if rank == min(res):
                print(f"soak: {result['soak_rounds']} rounds in {result['soak_s']:.1f} s")
            for case, label in UNCHECKED.items():
                print(f"[rank {rank}] {case} ({label}), stale bytes by chunk: "
                      f"{result['unchecked'][case]}")
            for f in result["failures"]:
                bad = True
                print(f"[rank {rank}] FAIL {f}")
        rc |= int(bad)
        if not bad:
            print(f"PASS: GIN {backend}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
