#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Armed puts to several peers at once: one send per channel, SendMany, or a group.

``--nranks`` ranks, one per GPU (default 4; pick GPUs with
``HIP_VISIBLE_DEVICES``). Each round, every rank puts ``size`` bytes to every
other rank, each put followed by a signal, and waits for the ``nranks - 1``
puts addressed to it. Rank 0 times the rounds with the device's constant-rate
counter; the table gives the time per round. One thread per rank does all of it.

Methods (``--methods``), each in its own set of processes:

* ``put``: today's ``gin.put`` + signal to each peer, on the Anvil SDMA backend;
* ``send``: an armed channel to each peer (``ArmedChannel``); every put of the
  launch is posted before the clock starts, and a round is one
  ``gin_armed_send`` per channel;
* ``many``: the same channels, but a round is one ``gin_armed_send_many``,
  which fences once for all of them;
* ``group``: one armed group to all peers (``ArmedGroup``); the kernel posts on
  its members (``gin_armed_group_channel``), and a round is one
  ``gin_armed_group_send``, a single store.

The armed methods need a gfx1250 GPU and the GIN Anvil SDMA backend;
elsewhere they report themselves unavailable, with RCCL's reason. Each armed
channel takes an SDMA queue of its own, and RCCL refuses one once the process
holds ``RCCL_GIN_ARMED_MAX_QUEUES`` (default 12) SDMA queues on the GPU, the
backend's included, so large ``--nranks`` may be refused too. An armed put is
at most 128 MiB. Each run checks that every rank got each peer's own chunk for
it, the signal counts, and what every armed call returned::

    python 06_gin_armed_exchange.py                      # MI450: 4 GPUs, all methods
    python 06_gin_armed_exchange.py --nranks 2 --sizes 8,65536

Across nodes, run one launcher per node (``--nodes``, ``--node-rank``,
``--rendezvous``); node 0 prints the table. Armed puts to another host need an
MI450 fabric pod and ``RCCL_GIN_ANVIL_FABRIC_POD=1 RCCL_GIN_ANVIL_FABRIC_MEM=1``.
"""

from __future__ import annotations

import argparse
import json
import sys

import torch

from gin_harness import (ARMED_DEPTH, ARMED_MAX_BYTES, EX_GROUP, EX_MANY, EX_PUT, EX_SEND,
                         GinRank, GinUnavailable, add_node_args, human, node_kwargs, on_host,
                         pattern, run_meta, run_ranks)

# method -> (k_exchange mode, GIN backend)
METHODS = {"put": (EX_PUT, "sdma"), "send": (EX_SEND, "armed"), "many": (EX_MANY, "armed"),
           "group": (EX_GROUP, "armed")}


def rank_main(rank, nranks, uid, backend, barrier, method, sizes, warmup, iters):
    mode = METHODS[method][0]
    if mode != EX_PUT and max(sizes) > ARMED_MAX_BYTES:
        raise GinUnavailable(f"rank {rank}: armed puts are at most {human(ARMED_MAX_BYTES)}; "
                             f"{method} skips --sizes up to {human(max(sizes))}")
    g = GinRank(rank, nranks, uid, nranks * max(sizes), backend)
    peers = g.exchange_peers()
    opened = 0
    try:
        if mode in (EX_SEND, EX_MANY):
            for p in peers:
                g.open_armed(p)
                opened += 1
        elif mode == EX_GROUP:
            g.open_armed_group(peers)
    except GinUnavailable as e:
        # Not close(): RCCL may refuse this rank alone, and the others would never join it there.
        g.close_armed()
        if mode == EX_GROUP:
            raise
        raise GinUnavailable(f"{e}\n(rank {rank}: {opened} of {len(peers)} armed channels were open "
                             "when RCCL refused the next)") from e
    initiator = rank == 0
    hz = g.calibrate_clock() if initiator else None
    rows, bad = [], []
    # Untimed pass: the first size otherwise pays one-time costs.
    barrier.wait()
    g.exchange(mode, sizes[0], 0, min(100, iters))
    for nbytes in sizes:
        g.fill_exchange(nbytes)
        barrier.wait()
        ticks = g.exchange(mode, nbytes, warmup, iters)
        for p in peers:
            got = on_host(g.dst[p * nbytes:(p + 1) * nbytes])
            want = pattern(GinRank.exchange_key(p, rank, nranks), nbytes, g.device)
            if not torch.equal(got, want):
                bad.append((nbytes, p))
        barrier.wait()
        if initiator:
            rows.append(dict(bytes=nbytes, round_us=ticks / hz / iters * 1e6, iters=iters))
    signals_ok = g.read_signals() == g.received
    g.close()
    return dict(rows=rows, tick_hz=hz, signals_ok=signals_ok, bad=bad, misses=g.armed_misses,
                probe=g.probe)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--methods", default="put,send,many,group",
                    help="put: gin.put to each peer; send, many, group: armed puts (gfx1250)")
    ap.add_argument("--nranks", type=int, default=None,
                    help="ranks in all (default: 4, or every GPU if fewer, times --nodes)")
    ap.add_argument("--sizes", default="8,4096,65536,1048576",
                    help="comma-separated byte sizes per peer (multiples of 8; armed: up to 128 MiB)")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--iters", type=int, default=1000,
                    help="timed rounds; warmup + iters is at most 4096 (an armed channel's depth)")
    ap.add_argument("--out", help="write the raw results as JSON (node 0 only)")
    ap.add_argument("--timeout", type=float, default=1800.0)
    add_node_args(ap)
    args = ap.parse_args()
    nranks = args.nranks or args.nodes * min(4, torch.cuda.device_count())
    if nranks < 2 or nranks % args.nodes or nranks // args.nodes > torch.cuda.device_count():
        print(f"--nranks {nranks}: needs at least 2 ranks, split evenly over {args.nodes} "
              f"node(s), at most {torch.cuda.device_count()} per node")
        return 1
    methods = args.methods.split(",")
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        print(f"unknown methods {unknown}; choose from {list(METHODS)}")
        return 1

    if args.iters < 1 or args.warmup < 0 or args.warmup + args.iters > ARMED_DEPTH:
        print(f"needs --iters >= 1, --warmup >= 0 and --warmup + --iters <= {ARMED_DEPTH}")
        return 1
    sz = [int(x) for x in args.sizes.split(",")]
    results, rc = {}, 0
    for method in methods:
        print(f"== {method}", flush=True)
        res = run_ranks(rank_main, nranks, METHODS[method][1], timeout=args.timeout,
                        method=method, sizes=sz, warmup=args.warmup, iters=args.iters,
                        **node_kwargs(args))
        bad = {r: v for r, v in res.items() if v[0] != "ok"}
        if bad:
            for r, (status, msg) in sorted(bad.items()):
                print(f"[rank {r}] {status.upper()}\n{msg}")
            if any(s == "error" for s, _ in bad.values()):
                rc = 1
            continue
        if not all(v[1]["signals_ok"] for v in res.values()):
            print(f"{method}: signal counters disagree with the host")
            rc = 1
        for r in sorted(res):
            for nbytes, p in res[r][1]["bad"]:
                print(f"{method}: rank {r} received wrong data from rank {p} at {nbytes} B")
                rc = 1
            if res[r][1]["misses"]:
                print(f"{method}: rank {r}: {res[r][1]['misses']} armed calls returned "
                      "other values than expected")
                rc = 1
        if 0 not in res:
            continue
        r0 = res[0][1]
        results[method] = r0
        print(f"   clock {r0['tick_hz'] / 1e6:.2f} MHz, {nranks} ranks", flush=True)

    if results:
        names = list(results)
        head = ["size per peer"] + [f"{m} (us/round)" for m in names]
        print("\n| " + " | ".join(head) + " |")
        print("|" + "---|" * len(head))
        for i, nbytes in enumerate(sz):
            cells = [human(nbytes)] + [f"{results[m]['rows'][i]['round_us']:.2f}" for m in names]
            print("| " + " | ".join(cells) + " |")
    if args.out and args.node_rank == 0:
        with open(args.out, "w") as f:
            json.dump(dict(meta=run_meta(), nranks=nranks, results=results), f, indent=1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
