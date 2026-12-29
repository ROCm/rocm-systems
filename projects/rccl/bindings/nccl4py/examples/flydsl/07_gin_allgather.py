#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""In-place all-gather over GIN put + signal from FlyDSL kernels, per backend.

Every rank sends its ``size`` bytes straight to every other rank: one
communicator over all ranks, no hierarchy. The output is ``nranks * size``
bytes and rank ``r``'s contribution already sits in sub-slot ``r`` of it, so
each put reads and writes the same window offset.

The contribution is split over ``blocks`` CTAs of one thread. CTA ``b`` puts
its chunk to every peer and signals ``b * nranks + r`` there, one signal per
CTA and sender, then waits for every sender's signal. A peer already on the
next all-gather therefore cannot stand in for one still on this one. One
kernel runs ``iters`` all-gathers back to back; the time per all-gather is
the first CTA's start to the last CTA's end, on the device counter, over
``iters``.

Checks, per size: every sub-slot against the sender's pattern, and every
signal counter against what the host expects, so a lost or duplicated signal
fails even when the data happens to be right.

On the SDMA backend each GPU on the node gets its own queue, and GPUs on
other hosts share queues once the queues reach the GPU's SDMA engine count
(RCCL_GIN_ANVIL_* logs the plan at NCCL_DEBUG=INFO). A 32-rank communicator
fills every engine that way.

One node::

    python 07_gin_allgather.py --backends sdma --nranks 8

Hosts of an MI450 fabric pod, one launcher per node, the same arguments on
each (Anvil SDMA reaches other hosts only inside a pod)::

    RCCL_GIN_ANVIL_FABRIC_POD=1 RCCL_GIN_ANVIL_FABRIC_MEM=1 \\
    python 07_gin_allgather.py --backends sdma --nranks 32 --nodes 8 \\
        --node-rank $N --rendezvous node0:29500
"""

from __future__ import annotations

import argparse
import json
import sys

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx

from gin_harness import (COOP_BYTES, MAX_BLOCKS, MO_ACQUIRE, MO_RELAXED, NET_BYTES, NUM_SIGNALS,
                         GinRank, _clock, _halves, _load_u64, _put, _setup, _store_lsa_time, _u64,
                         _wait, _world, add_node_args, human, node_kwargs, on_host, ops, pattern,
                         run_meta, run_ranks, zero_, zeros)

KIB, MIB = 1 << 10, 1 << 20
BLOCK_BYTES = 256 * KIB         # one CTA per this much of a contribution, up to MAX_BLOCKS


@flyc.kernel
def k_allgather(dc_lo: fx.Int32, dc_hi: fx.Int32, net_lo: fx.Int32, net_hi: fx.Int32,
                coop_lo: fx.Int32, coop_hi: fx.Int32, win_lo: fx.Int32, win_hi: fx.Int32,
                slot_lo: fx.Int32, slot_hi: fx.Int32, chunk_lo: fx.Int32, chunk_hi: fx.Int32,
                bases_lo: fx.Int32, bases_hi: fx.Int32, times_lo: fx.Int32, times_hi: fx.Int32,
                nblocks: fx.Int32, iters: fx.Int32):
    """``iters`` all-gathers; CTA b moves chunk b of every contribution."""
    b, _, _ = fx.block_idx
    bi = fx.Int32(b)
    dc = ops.recombine(dc_lo, dc_hi)
    net = fx.Uint64(ops.recombine(net_lo, net_hi)) + _u64(bi) * NET_BYTES
    coop = fx.Uint64(ops.recombine(coop_lo, coop_hi)) + _u64(bi) * COOP_BYTES
    ops.coop_init_thread(coop)
    ops.gin_init(net, ops.gin_backend_mask_all(), dc, fx.Int32(0))
    win = ops.recombine(win_lo, win_hi)
    times = ops.recombine(times_lo, times_hi)
    slot = fx.Uint64(ops.recombine(slot_lo, slot_hi))
    chunk = fx.Uint64(ops.recombine(chunk_lo, chunk_hi))
    base = _load_u64(ops.recombine(bases_lo, bases_hi), bi)
    team = _world(dc)
    n, r, _ = team
    size = chunk * _u64(nblocks)
    off = slot + size * _u64(r) + chunk * _u64(bi)
    t0 = _clock()
    for i in fx.range(iters):
        for k in fx.range(fx.Int32(1), n):
            _put(net, team, (r + k) % n, win, off, off, chunk, bi * n + r, coop)
        for k in fx.range(fx.Int32(1), n):
            _wait(net, coop, bi * n + (r + n - k) % n, base + _u64(i) + 1)
    _store_lsa_time(times, bi, _clock())
    _store_lsa_time(times, fx.Int32(MAX_BLOCKS) + bi, t0)
    ops.gin_flush(net, coop, fx.Int32(MO_ACQUIRE))


@flyc.kernel
def k_read(dc_lo: fx.Int32, dc_hi: fx.Int32, net_lo: fx.Int32, net_hi: fx.Int32,
           coop_lo: fx.Int32, coop_hi: fx.Int32, out_lo: fx.Int32, out_hi: fx.Int32,
           count: fx.Int32):
    _, net, _ = _setup(dc_lo, dc_hi, net_lo, net_hi, coop_lo, coop_hi)
    out = ops.recombine(out_lo, out_hi)
    for s in fx.range(count):
        _store_lsa_time(out, s, ops.gin_read_signal(net, fx.Uint32(s), fx.Int32(64),
                                                    fx.Int32(MO_RELAXED)))


@flyc.jit
def launch_allgather(a0: fx.Int32, a1: fx.Int32, a2: fx.Int32, a3: fx.Int32, a4: fx.Int32,
                     a5: fx.Int32, a6: fx.Int32, a7: fx.Int32, s0: fx.Int32, s1: fx.Int32,
                     c0: fx.Int32, c1: fx.Int32, b0: fx.Int32, b1: fx.Int32, t0: fx.Int32,
                     t1: fx.Int32, nblocks: fx.Int32 = 1, iters: fx.Int32 = 1,
                     stream: fx.Stream = fx.Stream(None)):
    k_allgather(a0, a1, a2, a3, a4, a5, a6, a7, s0, s1, c0, c1, b0, b1, t0, t1,
                fx.Int32(nblocks), fx.Int32(iters)).launch(
        grid=(nblocks, 1, 1), block=(1, 1, 1), stream=stream)


@flyc.jit
def launch_read(a0: fx.Int32, a1: fx.Int32, a2: fx.Int32, a3: fx.Int32, a4: fx.Int32,
                a5: fx.Int32, o0: fx.Int32, o1: fx.Int32, count: fx.Int32 = 1,
                stream: fx.Stream = fx.Stream(None)):
    k_read(a0, a1, a2, a3, a4, a5, o0, o1, fx.Int32(count)).launch(
        grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


def blocks_for(size, cap):
    """CTAs for a contribution of ``size`` bytes: one per BLOCK_BYTES, a power of two up to cap."""
    blocks = 1
    while blocks * 2 <= cap and size // (blocks * 2) >= BLOCK_BYTES:
        blocks *= 2
    return blocks


def rank_main(rank, nranks, uid, backend, barrier, sizes, max_blocks, budget):
    nsig = max(NUM_SIGNALS, max_blocks * nranks)
    g = GinRank(rank, nranks, uid, nranks * max(sizes), backend, signals=nsig)
    hz = g.calibrate_clock()
    rounds = [0] * max_blocks
    bases = zeros(max_blocks, torch.int64, g.device)
    times = zeros(2 * MAX_BLOCKS, torch.int64, g.device)
    signals = zeros(nsig, torch.int64, g.device)
    rows, failures = [], []

    def allgather(size, blocks, iters):
        bases.copy_(torch.tensor(rounds, dtype=torch.int64))
        barrier.wait()
        launch_allgather(*g.handles(), *_halves(g.slot, size // blocks, bases.data_ptr(),
                                                times.data_ptr()),
                         nblocks=blocks, iters=iters)
        torch.cuda.synchronize()
        for b in range(blocks):
            rounds[b] += iters
        t = times.tolist()
        return (max(t[:blocks]) - min(t[MAX_BLOCKS:MAX_BLOCKS + blocks])) & ((1 << 64) - 1)

    for size in sizes:
        blocks = blocks_for(size, max_blocks)
        zero_(g.dst)
        g.dst[rank * size:(rank + 1) * size].copy_(pattern(rank, size, g.device))
        torch.cuda.synchronize()
        iters = max(5, min(200, budget // (size * nranks)))
        allgather(size, blocks, max(2, iters // 10))   # warm-up
        ticks = allgather(size, blocks, iters)
        for peer in range(nranks):
            got = on_host(g.dst[peer * size:(peer + 1) * size])
            if not torch.equal(got, pattern(peer, size, g.device)):
                failures.append(f"rank {rank}: {human(size)} sub-slot {peer} is wrong")
        rows.append(dict(bytes=size, blocks=blocks, iters=iters, us=ticks / hz / iters * 1e6))

    barrier.wait()
    launch_read(*g.handles()[:6], *_halves(signals.data_ptr()), count=max_blocks * nranks)
    torch.cuda.synchronize()
    got = signals[:max_blocks * nranks].tolist()
    want = [0 if s % nranks == rank else rounds[s // nranks] for s in range(max_blocks * nranks)]
    if got != want:
        bad = [s for s in range(len(want)) if got[s] != want[s]]
        failures.append(f"rank {rank}: {len(bad)} signal counter(s) off; first: signal {bad[0]} "
                        f"is {got[bad[0]]}, expected {want[bad[0]]}")
    barrier.wait()
    g.close()
    return dict(rows=rows, failures=failures, tick_hz=hz)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backends", default="sdma,proxy")
    ap.add_argument("--nranks", type=int, default=min(8, torch.cuda.device_count()),
                    help="world size, over every node")
    ap.add_argument("--min", type=int, default=8, help="smallest contribution per rank, bytes")
    ap.add_argument("--max", type=int, default=16 * MIB, help="largest contribution per rank")
    ap.add_argument("--sizes", help="comma-separated contributions (powers of two); overrides "
                    "--min and --max")
    ap.add_argument("--max-blocks", type=int, default=MAX_BLOCKS)
    ap.add_argument("--budget", type=int, default=2048 * MIB,
                    help="output bytes per size; sets the iteration count")
    ap.add_argument("--require", action="store_true",
                    help="fail, rather than skip, when a backend does not come up")
    ap.add_argument("--out", help="write the results as JSON (node 0 only)")
    ap.add_argument("--timeout", type=float, default=1800.0)
    add_node_args(ap)
    args = ap.parse_args()
    if args.nranks < 2:
        print("needs at least 2 ranks")
        return 1
    backends = args.backends.split(",")
    if not set(backends) <= {"sdma", "proxy"}:
        print("--backends takes sdma and proxy; an all-gather needs GIN")
        return 1
    if not 1 <= args.max_blocks <= MAX_BLOCKS:
        print(f"--max-blocks must be in [1, {MAX_BLOCKS}]")
        return 1
    sizes = ([int(x) for x in args.sizes.split(",")] if args.sizes else
             [1 << i for i in range(args.min.bit_length() - 1, args.max.bit_length())])
    if any(s < 8 or s & (s - 1) for s in sizes):
        print("sizes must be powers of two of at least 8 bytes")
        return 1

    rc, results = 0, {}
    for backend in backends:
        print(f"\n===== GIN {backend}: all-gather over {args.nranks} ranks =====", flush=True)
        res = run_ranks(rank_main, args.nranks, backend, timeout=args.timeout, sizes=sizes,
                        max_blocks=args.max_blocks, budget=args.budget, **node_kwargs(args))
        statuses = {s for s, _ in res.values()}
        if statuses == {"unavailable"} and not args.require:
            print(f"SKIP: {next(iter(res.values()))[1]}")
            continue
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
            rc = 1
            continue
        ours = sorted(res)
        print(f"ranks {ours[0]}-{ours[-1]} on this node; the slowest of them per size")
        print("| size per rank | output | CTAs | time (us) | algbw (GB/s) |")
        print("|---|---|---|---|---|")
        rows = []
        for i, size in enumerate(sizes):
            us = max(res[r][1]["rows"][i]["us"] for r in ours)
            row = res[ours[0]][1]["rows"][i]
            rows.append(dict(bytes=size, blocks=row["blocks"], iters=row["iters"], us=us))
            print(f"| {human(size)} | {human(size * args.nranks)} | {row['blocks']} | {us:.2f} "
                  f"| {size * args.nranks / us / 1e3:.2f} |")
        results[backend] = rows
        print(f"PASS: GIN {backend}")
    if args.out and args.node_rank == 0:
        with open(args.out, "w") as f:
            json.dump(dict(meta=run_meta(), nranks=args.nranks, results=results), f, indent=1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
