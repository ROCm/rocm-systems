#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""GIN put+signal latency and bandwidth from FlyDSL kernels, per backend.

Two ranks (the first two visible GPUs; pick others with
``HIP_VISIBLE_DEVICES``). For each size from ``--min`` to ``--max``:

* latency: one thread per rank ping-pongs put+signal; the one-way latency
  is the timed round trips divided by ``2 * iters``;
* bandwidth: rank 0 issues ``iters`` back-to-back put+signal, rank 1 waits
  for the last signal and acks; bandwidth is ``iters * size`` over that time.

The ``lsa`` baseline does the same without GIN: up to 64 CTAs of 256
threads copy into the peer's window through its LSA pointer and raise a
per-CTA flag there (in the bandwidth test, once after the last copy).

``armed`` (gfx1250 only, experimental) is ``sdma`` with pre-armed puts: each
rank opens an armed channel (an SDMA queue of its own) to its peer, posts every
put of a launch before the clock starts, and sends each with a single store
(``ops.gin_armed_post`` / ``gin_armed_send``). The peer waits on the same
signal as for ``sdma``. Elsewhere it reports itself unavailable. Across hosts
it needs an MI450 fabric pod and ``RCCL_GIN_ANVIL_FABRIC_POD=1
RCCL_GIN_ANVIL_FABRIC_MEM=1``. An armed put is at most 128 MiB; with larger
``--sizes`` the column reports itself unavailable.

Times come from the device's constant-rate counter, read inside the
kernel, so kernel launch and host skew between the ranks are excluded.
Each backend runs in its own pair of processes because ``NCCL_GIN_TYPE`` is
read at communicator init::

    python 02_gin_pingpong.py --backends sdma,proxy --out mi300x.json
    python 02_gin_pingpong.py --backends sdma,armed     # MI450: armed vs today's put

Across two nodes (one rank each; node 0 prints the table; ``lsa`` reports
itself unavailable unless both share an LSA team, as on a fabric pod)::

    python 02_gin_pingpong.py --backends sdma --nodes 2 --node-rank $N \\
        --rendezvous node0:29500
"""

from __future__ import annotations

import argparse
import json
import sys

import torch

from gin_harness import (ARMED_MAX_BYTES, GinRank, GinUnavailable, add_node_args, human,
                         node_kwargs, on_host, pattern, run_meta, run_ranks)

MIB = 1 << 20


def sizes(lo, hi, step):
    out, s = [], lo
    while s <= hi:
        out.append(s)
        s *= step
    return out


def rank_main(rank, nranks, uid, backend, barrier, sizes, lat_budget, bw_budget):
    if backend == "armed" and max(sizes) > ARMED_MAX_BYTES:
        raise GinUnavailable(f"rank {rank}: armed puts are at most {human(ARMED_MAX_BYTES)}; "
                             f"armed skips sizes up to {human(max(sizes))}")
    g = GinRank(rank, nranks, uid, max(sizes), backend)
    if not g.gin and g.probe["lsa_size"] < nranks:
        # The kernel would store through a peer pointer the LSA team does not have.
        lsa = g.probe["lsa_size"]
        g.close()
        raise GinUnavailable(f"rank {rank}: lsa needs both ranks in one LSA team, "
                             f"which has {lsa} of {nranks}")
    peer, initiator = 1 - rank, rank == 0
    if backend == "armed":
        try:
            g.open_armed(peer)
        except GinUnavailable:
            # Not close(): RCCL may refuse this rank alone, and the other would never join it.
            g.close_armed()
            raise
        pingpong, stream = g.armed_pingpong, g.armed_stream
    else:
        pingpong = g.pingpong if g.gin else g.lsa_pingpong
        stream = g.stream if g.gin else g.lsa_stream
    hz = g.calibrate_clock() if initiator else None
    rows, bad = [], []
    # Untimed pass: the first size otherwise pays one-time costs that the
    # in-kernel warm-up does not cover.
    barrier.wait()
    pingpong(peer, initiator, sizes[0], warmup=0, iters=1000)
    for nbytes in sizes:
        g.fill(nbytes)
        iters = max(5, min(1000, lat_budget // nbytes))
        barrier.wait()
        ticks = pingpong(peer, initiator, nbytes, warmup=max(2, iters // 10), iters=iters)
        if not torch.equal(on_host(g.dst[:nbytes]), pattern(peer, nbytes, g.device)):
            bad.append(nbytes)
        barrier.wait()
        bw_iters = max(4, min(500, bw_budget // nbytes))
        stream(peer, initiator, nbytes, iters=max(2, bw_iters // 10))   # warm-up
        barrier.wait()
        bw_ticks = stream(peer, initiator, nbytes, iters=bw_iters)
        barrier.wait()
        if initiator:
            lat_us = ticks / hz / (2 * iters) * 1e6
            bw_gbs = bw_iters * nbytes / (bw_ticks / hz) / 1e9
            rows.append(dict(bytes=nbytes, lat_us=lat_us, lat_iters=iters,
                             bw_gbs=bw_gbs, bw_iters=bw_iters))
    signals_ok = not g.gin or g.read_signals() == g.received
    g.close()
    return dict(rows=rows, tick_hz=hz, signals_ok=signals_ok, bad_sizes=bad, probe=g.probe)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backends", default="sdma,armed,proxy,lsa",
                    help="lsa: no GIN, CTAs store into the peer window (the baseline); "
                         "armed: sdma with pre-armed puts (gfx1250)")
    ap.add_argument("--min", type=int, default=8)
    ap.add_argument("--max", type=int, default=128 * MIB)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--sizes", help="comma-separated byte sizes (multiples of 8); overrides the sweep")
    ap.add_argument("--lat-budget", type=int, default=512 * MIB,
                    help="bytes per latency point; sets the iteration count")
    ap.add_argument("--bw-budget", type=int, default=4096 * MIB,
                    help="bytes per bandwidth point; sets the iteration count")
    ap.add_argument("--out", help="write the raw results as JSON (node 0 only)")
    ap.add_argument("--timeout", type=float, default=1800.0)
    add_node_args(ap)
    args = ap.parse_args()
    if args.nodes not in (1, 2):
        print("runs on one node or two")
        return 1
    if args.nodes == 1 and torch.cuda.device_count() < 2:
        print("needs 2 GPUs")
        return 1

    sz = ([int(x) for x in args.sizes.split(",")] if args.sizes
          else sizes(args.min, args.max, args.step))
    results, rc = {}, 0
    for backend in args.backends.split(","):
        print(f"== {backend}", flush=True)
        res = run_ranks(rank_main, 2, backend, timeout=args.timeout, sizes=sz,
                        lat_budget=args.lat_budget, bw_budget=args.bw_budget,
                        **node_kwargs(args))
        bad = {r: v for r, v in res.items() if v[0] != "ok"}
        if bad:
            for r, (status, msg) in sorted(bad.items()):
                print(f"[rank {r}] {status.upper()}\n{msg}")
            if any(s == "error" for s, _ in bad.values()):
                rc = 1
            continue
        if not all(v[1]["signals_ok"] for v in res.values()):
            print(f"{backend}: signal counters disagree with the host")
            rc = 1
        for r in sorted(res):
            if res[r][1]["bad_sizes"]:
                print(f"{backend}: rank {r} received wrong data at sizes {res[r][1]['bad_sizes']}")
                rc = 1
        if 0 not in res:
            continue
        r0 = res[0][1]
        results[backend] = r0
        print(f"   clock {r0['tick_hz'] / 1e6:.2f} MHz, probe {r0['probe']}", flush=True)

    if results:
        names = list(results)
        head = ["size"] + [f"{b} lat (us)" for b in names] + [f"{b} BW (GB/s)" for b in names]
        print("\n| " + " | ".join(head) + " |")
        print("|" + "---|" * len(head))
        for i, nbytes in enumerate(sz):
            cells = [human(nbytes)]
            cells += [f"{results[b]['rows'][i]['lat_us']:.2f}" for b in names]
            cells += [f"{results[b]['rows'][i]['bw_gbs']:.2f}" for b in names]
            print("| " + " | ".join(cells) + " |")
    if args.out and args.node_rank == 0:
        with open(args.out, "w") as f:
            json.dump(dict(meta=run_meta(), results=results), f, indent=1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
