#!/usr/bin/env python3
"""
Compare pytorch_triton_bench.py results of two rocSHMEM builds.

  pytorch_triton_bench_compare.py --a A_r1.json A_r2.json ... --b B_r1.json B_r2.json ...
         [--threshold 5] [--names-a develop --names-b develop+branch]

Runs of the same build are pooled: for each benchmark the per-run medians are
collected and summarised by their median (min..max shown). A difference is only
called a regression/improvement when it exceeds --threshold percent AND the run
ranges of the two builds do not overlap, so ordinary run-to-run noise is not
reported as a change.
"""
import argparse
import json
import statistics


def load(paths):
    runs = [json.load(open(p)) for p in paths]
    names = sorted({n for r in runs for n in r["results"]})
    out = {}
    for n in names:
        rs = [r["results"][n] for r in runs if n in r["results"]]
        out[n] = dict(
            med=[r["median_us"] for r in rs],
            cold=[r["cold_s"] for r in rs if r.get("cold_s") is not None],
            static=rs[0].get("static", {}),
            kind=rs[0]["kind"],
        )
    return out, runs


def stat(v):
    return statistics.median(v), min(v), max(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--name-a", default="A")
    ap.add_argument("--name-b", default="B")
    ap.add_argument("--threshold", type=float, default=5.0, help="percent")
    args = ap.parse_args()
    A, ra = load(args.a)
    B, rb = load(args.b)
    na, nb, thr = args.name_a, args.name_b, args.threshold

    print(f"# {na} ({len(ra)} runs) vs {nb} ({len(rb)} runs); threshold {thr}%\n")
    print(f"- {na} lib: {ra[0]['lib']}\n- {nb} lib: {rb[0]['lib']}\n- {ra[0]['arch']}, torch {ra[0]['torch']}, triton {ra[0]['triton']}\n")

    print("## Runtime per operation (us; median of per-run medians, [min..max over runs])\n")
    print(f"| benchmark | {na} | {nb} | {nb}/{na} | verdict |")
    print("|---|---|---|---|---|")
    verdicts = {"REGRESSION": [], "improvement": [], "same": []}
    for n in A:
        if n not in B:
            continue
        ma, lo_a, hi_a = stat(A[n]["med"])
        mb, lo_b, hi_b = stat(B[n]["med"])
        ratio = mb / ma
        pct = (ratio - 1) * 100
        if pct > thr and lo_b > hi_a:
            v = "REGRESSION"
        elif pct < -thr and hi_b < lo_a:
            v = "improvement"
        else:
            v = "same"
        verdicts[v].append((n, pct))
        print(f"| {n} | {ma:.3f} [{lo_a:.3f}..{hi_a:.3f}] | {mb:.3f} [{lo_b:.3f}..{hi_b:.3f}] | "
              f"{ratio:.3f} ({pct:+.1f}%) | {v if v != 'same' else ''} |")
    print()
    for v, items in verdicts.items():
        print(f"- {v}: {len(items)}" + (" -> " + ", ".join(f"{n} ({p:+.1f}%)" for n, p in items) if v != "same" and items else ""))

    print("\n## Static code metrics of the compiled Triton kernels\n")
    print(f"| benchmark | metric | {na} | {nb} |")
    print("|---|---|---|---|")
    rows = 0
    for n in A:
        if n not in B:
            continue
        sa, sb = A[n]["static"], B[n]["static"]
        for k in ("kernel_instr", "instr_total", "n_regs", "n_spills", "scratch", "lds", "calls", "functions", "hsaco_bytes"):
            if k in sa or k in sb:
                if sa.get(k) != sb.get(k):
                    rows += 1
                    print(f"| {n} | {k} | {sa.get(k)} | {sb.get(k)} |")
    if not rows:
        print("| (all benchmarks) | all metrics | identical | identical |")
    print(f"\n{rows} differing static metric(s).")

    print("\n## Cold compile + first launch (s, only benchmarks that compiled a new kernel)\n")
    ca = [x for n in A if n in B for x in A[n]["cold"]]
    cb = [x for n in A if n in B for x in B[n]["cold"]]
    if ca and cb:
        print(f"total over matrix: {na} {sum(ca)/len(ra):.1f}s per run, {nb} {sum(cb)/len(rb):.1f}s per run")
        print(f"\n| benchmark | {na} | {nb} | {nb}/{na} |\n|---|---|---|---|")
        for n in A:
            if n in B and A[n]["cold"] and B[n]["cold"]:
                x, y = stat(A[n]["cold"])[0], stat(B[n]["cold"])[0]
                print(f"| {n} | {x:.2f} | {y:.2f} | {y/x:.2f} |")


if __name__ == "__main__":
    main()
