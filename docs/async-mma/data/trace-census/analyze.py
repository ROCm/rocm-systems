#!/usr/bin/env python3
"""Reduce the trace-cache census and timing runs to the numbers that decide the design.

usage: analyze.py [runs-dir]

Census rows are dynamic superblocks: a run of issued instructions ending at a
*taken* control transfer or a program terminator, keyed by the PC it started
from. A not-taken branch does not end a block, which is exactly the superblock
a trace cache would record.
"""
import collections
import glob
import os
import statistics as st
import sys

ROOT = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "runs")
CATS = ["salu", "valu", "mfma", "vmem", "lds", "smem", "wait", "barrier", "branch_nt", "other"]


class Block:
    __slots__ = ("leader", "visits", "lmin", "lmax", "lmean", "nt", "ni", "parks", "terms",
                 "cat", "succ")

    def __init__(self, row):
        self.leader = int(row["leader"], 16)
        self.visits = int(row["visits"])
        self.lmin = int(row["len_min"])
        self.lmax = int(row["len_max"])
        self.lmean = float(row["len_mean"])
        self.nt = int(row["not_taken"])
        self.ni = int(row["not_issued"])
        self.parks = int(row.get("parks", 0))
        self.terms = parse_pairs(row["term"], str)
        self.cat = {c: int(row[c]) for c in CATS}
        self.succ = parse_pairs(row["succ"], lambda s: int(s, 16))

    @property
    def insns(self):
        return self.lmean * self.visits


def parse_pairs(field, key):
    out = {}
    for item in (field or "").split(","):
        if not item:
            continue
        name, _, count = item.rpartition(":")
        if name:
            out[key(name)] = int(count)
    return out


def load_cell(path_glob):
    blocks = {}
    for path in glob.glob(path_glob):
        with open(path) as fh:
            header = fh.readline().rstrip("\n").split("\t")
            for line in fh:
                row = dict(zip(header, line.rstrip("\n").split("\t")))
                b = Block(row)
                if b.leader in blocks:  # merge across processes
                    o = blocks[b.leader]
                    total = o.insns + b.insns
                    o.visits += b.visits
                    o.lmean = total / o.visits if o.visits else 0
                    o.lmin = min(o.lmin, b.lmin)
                    o.lmax = max(o.lmax, b.lmax)
                    o.nt += b.nt
                    o.ni += b.ni
                    o.parks += b.parks
                    for k, v in b.terms.items():
                        o.terms[k] = o.terms.get(k, 0) + v
                    for k, v in b.cat.items():
                        o.cat[k] += v
                    for k, v in b.succ.items():
                        o.succ[k] = o.succ.get(k, 0) + v
                else:
                    blocks[b.leader] = b
    return blocks


def coverage(blocks, fraction):
    """Distinct leaders needed to cover `fraction` of dynamic instructions."""
    total = sum(b.insns for b in blocks.values())
    if total == 0:
        return 0, 0.0
    acc = 0
    for n, b in enumerate(sorted(blocks.values(), key=lambda b: -b.insns), 1):
        acc += b.insns
        if acc >= fraction * total:
            return n, total
    return len(blocks), total


def superblock_len(blocks, threshold):
    """Expected trace length if a trace chains through dominant successors.

    Starting at each leader, extend while the dominant successor's share of the
    block's visits is at least `threshold` and the chain has not revisited a
    leader. Weighted by the leader's dynamic instruction count.
    """
    lengths, weights = [], []
    for start in blocks.values():
        seen, length, cur = {start.leader}, 0.0, start
        while True:
            length += cur.lmean
            if not cur.succ:
                break
            nxt, n = max(cur.succ.items(), key=lambda kv: kv[1])
            if n < threshold * cur.visits or nxt in seen or nxt not in blocks:
                break
            seen.add(nxt)
            cur = blocks[nxt]
        lengths.append(length)
        weights.append(start.insns)
    tot = sum(weights) or 1
    return sum(l * w for l, w in zip(lengths, weights)) / tot


def weighted(blocks, fn):
    tot = sum(b.insns for b in blocks.values()) or 1
    return sum(fn(b) * b.insns for b in blocks.values()) / tot


def main():
    cells = []
    for census in sorted(glob.glob(f"{ROOT}/census/*/*/*/census.tsv.*")):
        case_dir = os.path.dirname(census)
        target, group, case = case_dir.split("/")[-3:]
        key = (target, group, case)
        if any(c[0] == key for c in cells):
            continue
        blocks = load_cell(os.path.join(case_dir, "census.tsv.*"))
        if blocks:
            cells.append((key, blocks))

    print(f"{'target':8s} {'case':26s} {'insns':>12s} {'blocks':>7s} {'n99':>5s} "
          f"{'len_w':>7s} {'det':>6s} {'cont':>6s} {'sb95':>8s} {'sb99':>8s} "
          f"{'guards':>7s} {'stable':>7s}")
    rows = []
    for (target, group, case), blocks in cells:
        n99, total = coverage(blocks, 0.99)
        n50, _ = coverage(blocks, 0.50)
        len_w = weighted(blocks, lambda b: b.lmean)
        # Determinism among visits that continue: a block whose last visit ran
        # off the end of the program has no successor and must not count as
        # unpredictable. `cont` is how often a visit continues at all.
        det = weighted(blocks, lambda b: (max(b.succ.values()) / sum(b.succ.values()))
                       if b.succ else 1.0)
        cont = weighted(blocks, lambda b: sum(b.succ.values()) / b.visits if b.visits else 0.0)
        sb95 = superblock_len(blocks, 0.95)
        sb99 = superblock_len(blocks, 0.99)
        guards = weighted(blocks, lambda b: b.nt / b.visits if b.visits else 0)
        stable = weighted(blocks, lambda b: 1.0 if b.lmin == b.lmax else 0.0)
        rows.append(dict(target=target, group=group, case=case, insns=total,
                         blocks=len(blocks), n50=n50, n99=n99, len_w=len_w, det=det,
                         sb95=sb95, sb99=sb99, guards=guards, stable=stable,
                         cont=cont, b=blocks))
        print(f"{target:8s} {case[:26]:26s} {total:12.0f} {len(blocks):7d} {n99:5d} "
              f"{len_w:7.1f} {det:6.3f} {cont:6.3f} {sb95:8.1f} {sb99:8.1f} "
          f"{guards:7.2f} {stable:7.2f}")

    if not rows:
        print("no census data")
        return

    print()
    print("Weighted by dynamic instructions, across all cells:")
    for name, key in [("block length", "len_w"), ("dominant-successor prob", "det"),
                      ("visits that continue", "cont"),
                      ("superblock len @95%", "sb95"), ("superblock len @99%", "sb99"),
                      ("internal guards/block", "guards"), ("fixed-length blocks", "stable")]:
        v = [r[key] for r in rows]
        print(f"  {name:26s} mean {st.mean(v):8.2f}  median {st.median(v):8.2f}  "
              f"min {min(v):7.2f}  max {max(v):8.2f}")
    print(f"  {'leaders for 99% of insns':26s} mean {st.mean([r['n99'] for r in rows]):8.1f}  "
          f"median {st.median([r['n99'] for r in rows]):8.1f}  "
          f"max {max(r['n99'] for r in rows):8d}")
    print(f"  {'leaders for 50% of insns':26s} mean {st.mean([r['n50'] for r in rows]):8.1f}  "
          f"median {st.median([r['n50'] for r in rows]):8.1f}  "
          f"max {max(r['n50'] for r in rows):8d}")
    print(f"  {'distinct leaders':26s} mean {st.mean([r['blocks'] for r in rows]):8.1f}  "
          f"median {st.median([r['blocks'] for r in rows]):8.1f}  "
          f"max {max(r['blocks'] for r in rows):8d}")

    print()
    print("What ends a block (share of taken transfers, instruction-weighted):")
    terms = collections.Counter()
    for r in rows:
        tot = sum(b.insns for b in r["b"].values()) or 1
        for b in r["b"].values():
            share = b.insns / tot / len(rows)
            visits = sum(b.terms.values()) or 1
            for name, n in b.terms.items():
                terms[name] += share * n / visits
    for name, share in terms.most_common(12):
        print(f"  {name:24s} {100 * share:5.1f}%")

    print()
    print("Instruction mix inside blocks (share, instruction-weighted):")
    mix = collections.Counter()
    for r in rows:
        tot = sum(sum(b.cat.values()) for b in r["b"].values()) or 1
        for b in r["b"].values():
            for c in CATS:
                mix[c] += b.cat[c] / tot / len(rows)
    for c, share in mix.most_common():
        print(f"  {c:24s} {100 * share:5.1f}%")

    # Timing side
    print()
    print("Dispatch tax (rdtsc phases):")
    print(f"{'target':8s} {'case':26s} {'cyc/insn':>9s} {'fetch':>7s} {'pre':>7s} "
          f"{'exec':>7s} {'post':>7s} {'tax_lo':>7s}")
    taxes = []
    for path in sorted(glob.glob(f"{ROOT}/timing/*/*/*/timing.txt.*")):
        target, group, case = os.path.dirname(path).split("/")[-3:]
        phases, cls, cpi = {}, {}, 0.0
        for line in open(path):
            f = line.split()
            if len(f) > 1 and f[1] == "totals":
                for kv in f[2:]:
                    k, _, v = kv.partition("=")
                    if k == "cycles_per_insn":
                        cpi = float(v)
                    else:
                        phases[k] = float(v)
            elif len(f) > 1 and f[1].startswith("class="):
                name = f[1].split("=")[1]
                cls[name] = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in f[3:]}
        if not phases:
            continue
        # Lower bound on removable work: fetch/decode + pre, everywhere, plus
        # post on non-memory instructions. Memory post is pipeline routing.
        grand = sum(sum(v.values()) for v in cls.values()) or 1
        tax = (sum(v.get("fetch_decode", 0) + v.get("pre", 0) for v in cls.values())
               + cls.get("nonmemory", {}).get("post", 0)) / grand
        taxes.append(tax)
        print(f"{target:8s} {case[:26]:26s} {cpi:9.0f} {phases.get('fetch_decode',0):7.3f} "
              f"{phases.get('pre',0):7.3f} {phases.get('exec',0):7.3f} "
              f"{phases.get('post',0):7.3f} {tax:7.3f}")
    if taxes:
        print(f"\n  tax (lower bound): mean {st.mean(taxes):.3f}  median {st.median(taxes):.3f}  "
              f"min {min(taxes):.3f}  max {max(taxes):.3f}")
        ceil = [1 / (1 - 0.7 * t) for t in taxes]
        print(f"  ceiling if 70% removed: mean {st.mean(ceil):.3f}x  median {st.median(ceil):.3f}x "
              f" max {max(ceil):.3f}x")


if __name__ == "__main__":
    main()
