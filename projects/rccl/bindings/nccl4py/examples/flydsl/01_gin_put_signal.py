#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""GIN put + signal correctness from FlyDSL kernels, per backend.

One process per GPU, on one node or several (``--nodes``). For each backend in ``--backends``
(``sdma`` = Anvil SDMA, ``proxy`` = host proxy) this checks:

* ping-pong put+signal between ranks 0 and 1, at sizes on both sides of the
  SDMA threshold (128 B by default; smaller puts are IPC stores), up to and
  past the 128 MiB SDMA segment size;
* back-to-back puts with one signal each, then a signal-only ack;
* all-pairs puts from 1, 4 and 16 CTAs, each CTA on its own signal (and on
  the SDMA backend, its own queue);
* that every rank's signal counters equal what the host expects, so a lost
  or duplicated signal fails even when the data happens to be right.

Needs ``RCCL_DEVICE_BC`` (or an installed RCCL) whose bitcode has the
backend compiled in; :func:`check_gin_backend` refuses to launch otherwise::

    python 01_gin_put_signal.py --backends sdma,proxy --nranks 8

Over several nodes, one launcher per node, the same arguments on each::

    python 01_gin_put_signal.py --backends sdma --nranks 16 --nodes 4 \\
        --node-rank $N --rendezvous node0:29500
"""

from __future__ import annotations

import argparse
import sys

import torch

from gin_harness import (SIG_BLOCK0, GinRank, add_node_args, node_kwargs, on_host, pattern,
                         run_ranks)

MIB = 1 << 20
PINGPONG_SIZES = [8, 128, 136, 4096, MIB, 128 * MIB, 128 * MIB + 4096, 160 * MIB]
STREAM_SIZES = [8, 136, MIB]
ALLPAIRS = [(64, 4), (64 * 1024, 1), (64 * 1024, 4), (64 * 1024, 16)]


def rank_main(rank, nranks, uid, backend, barrier, slot):
    g = GinRank(rank, nranks, uid, slot, backend)
    failures = []

    def expect(name, ok):
        if not ok:
            failures.append(f"rank {rank}: {name}")

    def step(fn=None):
        barrier.wait()
        if fn is not None:
            fn()
        barrier.wait()

    for nbytes in PINGPONG_SIZES:
        if nbytes > slot:
            continue
        g.fill(nbytes)
        if rank < 2:
            step(lambda: g.pingpong(peer=1 - rank, initiator=rank == 0, nbytes=nbytes,
                                    warmup=1, iters=4))
            expect(f"pingpong {nbytes} B", torch.equal(on_host(g.dst[:nbytes]),
                                                       pattern(1 - rank, nbytes, g.device)))
            expect(f"pingpong {nbytes} B wrote past the end",
                   nbytes == slot or int(on_host(g.dst[nbytes:nbytes + 64]).count_nonzero()) == 0)
        else:
            step()

    for nbytes in STREAM_SIZES:
        g.fill(nbytes)
        if rank < 2:
            step(lambda: g.stream(peer=1 - rank, initiator=rank == 0, nbytes=nbytes, iters=8))
            if rank == 1:
                expect(f"stream {nbytes} B", torch.equal(on_host(g.dst[:nbytes]),
                                                         pattern(0, nbytes, g.device)))
        else:
            step()

    for chunk, nblocks in ALLPAIRS:
        sub = chunk * nblocks
        g.fill(sub)
        step(lambda: g.allpairs(chunk, nblocks))
        for peer in range(nranks):
            if peer == rank:
                continue
            got = g.dst[peer * sub:(peer + 1) * sub]
            expect(f"allpairs chunk={chunk} blocks={nblocks} from {peer}",
                   torch.equal(on_host(got), pattern(peer, sub, g.device)))

    barrier.wait()
    signals = g.read_signals()
    expect(f"signal counters {signals} != expected {g.received}", signals == g.received)
    hz = g.calibrate_clock()
    probe = g.probe
    barrier.wait()
    g.close()
    return dict(failures=failures, probe=probe, tick_hz=hz,
                block_signals=signals[SIG_BLOCK0:SIG_BLOCK0 + 4])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backends", default="sdma,proxy")
    ap.add_argument("--nranks", type=int, default=min(8, torch.cuda.device_count()))
    ap.add_argument("--slot-mib", type=int, default=160,
                    help="per-rank src and dst slot size; the largest put is capped by it")
    ap.add_argument("--require", action="store_true",
                    help="fail, rather than skip, when a backend does not come up")
    ap.add_argument("--timeout", type=float, default=900.0)
    add_node_args(ap)
    args = ap.parse_args()
    if args.nranks < 2:
        print("needs at least 2 GPUs")
        return 1

    rc = 0
    for backend in args.backends.split(","):
        print(f"\n===== GIN {backend}: {args.nranks} ranks =====", flush=True)
        res = run_ranks(rank_main, args.nranks, backend, timeout=args.timeout,
                        slot=args.slot_mib * MIB, **node_kwargs(args))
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
            if rank == min(res):
                print(f"probe: {result['probe']}  clock: {result['tick_hz'] / 1e6:.2f} MHz")
            for f in result["failures"]:
                failed = True
                print(f"[rank {rank}] FAIL {f}")
        if failed:
            rc = 1
        else:
            print(f"PASS: GIN {backend}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
