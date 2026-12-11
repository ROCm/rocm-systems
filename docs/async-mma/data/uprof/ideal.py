#!/usr/bin/env python3
"""Join the uProf bucket shares with the measured async-MMA gains.

usage: ideal.py --runs DIR [--measured measured.tsv] [--out ideal.tsv]

For each workload:
  f        share of the emulation thread's CPU time in offloadable matrix work
           (mma.arith + mma.scale), measured on the non-MMA base binary
  ceiling  1/(1-f)          perfect overlap, enough helpers, zero hand-off cost
  ceil+iss 1/(1-f-f_issue)  as above but the MFMA issue wrapper also moves
  capture  (measured-1)/(ceiling-1)   how much of the ceiling the stack took
A capture above 100% means the measured gain cannot come from overlap alone:
the stack also made non-matrix work cheaper (policy unlocks, Layer 1/2).
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from buckets import analyze  # noqa: E402

KEYS = ["mma.arith", "mma.scale", "mma.issue", "vmem", "lds", "waitcheck",
        "issue", "valu", "salu", "transcend", "fenv", "sync", "libc", "stdlib", "host", "other"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="uprof/runs")
    ap.add_argument("--measured", default="uprof/measured.tsv")
    ap.add_argument("--ab", default="uprof/ab.tsv")
    ap.add_argument("--out", default="uprof/ideal.tsv")
    ap.add_argument("--json", default="uprof/ideal.json")
    a = ap.parse_args()

    meas = {}
    for i, ln in enumerate(open(a.measured)):
        if i == 0 or not ln.strip():
            continue
        p = ln.rstrip("\n").split("\t")
        meas[p[0]] = {"gain": float(p[1]), "helpers": int(p[2]), "note": p[3] if len(p) > 3 else ""}
    # measured A/B (base vs head) overrides the hand-kept table when present
    if a.ab and os.path.exists(a.ab):
        for i, ln in enumerate(open(a.ab)):
            if i == 0 or not ln.strip():
                continue
            p = ln.rstrip("\n").split("\t")
            if len(p) >= 4 and p[3]:
                meas[p[0]] = {"gain": float(p[3]), "helpers": 4,
                              "note": f"base {p[1]}s -> head {p[2]}s"}

    rows = []
    for name in sorted(os.listdir(a.runs)):
        d = os.path.join(a.runs, name)
        if not (os.path.exists(os.path.join(d, "cpu.db"))
                and os.path.exists(os.path.join(d, "meta.json"))):
            continue
        r = analyze(d)
        if not r:
            continue
        m = meas.get(name)
        r["measured"] = m["gain"] if m else None
        r["note"] = m["note"] if m else ""
        if m and r["ceiling_inf"] and r["ceiling_inf"] > 1.0001:
            r["capture"] = (m["gain"] - 1) / (r["ceiling_inf"] - 1)
        else:
            r["capture"] = None
        if m and r["ceiling_plan"] and r["ceiling_plan"] > 1.0001:
            r["capture_plan"] = (m["gain"] - 1) / (r["ceiling_plan"] - 1)
        else:
            r["capture_plan"] = None
        rows.append(r)

    rows.sort(key=lambda r: -(r["f_offloadable"]))
    hdr = ["case", "arch", "kernel_s", "cu_s", "mma", "scale", "mma_iss", "vmem", "lds",
           "wait", "issue", "valu", "salu", "exp", "fenv", "sync", "libc", "other", "f", "ceiling",
           "ceil+iss", "ceil_plan", "ceil_strand", "measured", "capture", "cap_plan"]
    out = ["\t".join(hdr)]
    for r in rows:
        b = r["buckets"]
        g = lambda k: 100 * b.get(k, 0.0)
        other = g("stdlib") + g("host") + g("other")
        out.append("\t".join([
            r["case"], r["arch"], f"{r['t_s']:.3f}" if r["t_s"] else "",
            f"{r['cu_samples']/1000:.1f}",
            f"{g('mma.arith'):.1f}", f"{g('mma.scale'):.1f}", f"{g('mma.issue'):.1f}",
            f"{g('vmem'):.1f}", f"{g('lds'):.1f}", f"{g('waitcheck'):.1f}",
            f"{g('issue'):.1f}", f"{g('valu'):.1f}", f"{g('salu'):.1f}",
            f"{g('transcend'):.1f}", f"{g('fenv'):.1f}",
            f"{g('sync'):.1f}", f"{g('libc'):.1f}", f"{other:.1f}",
            f"{100*r['f_offloadable']:.1f}", f"{r['ceiling_inf']:.2f}",
            f"{r['ceiling_plus_issue']:.2f}", f"{r['ceiling_plan']:.2f}", f"{r['ceiling_strand']:.2f}",
            f"{r['measured']:.2f}" if r["measured"] else "",
            f"{100*r['capture']:.0f}%" if r["capture"] else "",
            f"{100*r['capture_plan']:.0f}%" if r.get("capture_plan") else ""]))
    txt = "\n".join(out)
    print(txt)

    # second table: what each bucket is worth on its own, 1/(1-f_bucket)
    free = ["mma.arith+mma.scale", "mma.issue", "waitcheck", "vmem", "lds", "valu", "issue", "transcend", "fenv", "sync+libc"]
    out2 = ["\t".join(["case"] + ["free:" + f for f in free])]
    for r in rows:
        b = r["buckets"]
        vals = []
        for f in free:
            s = sum(b.get(k, 0.0) for k in f.split("+"))
            vals.append(f"{1/(1-s):.2f}" if s < 0.999 else "inf")
        out2.append("\t".join([r["case"]] + vals))
    txt2 = "\n".join(out2)
    print("\n" + txt2)

    open(a.out, "w").write(txt + "\n\n" + txt2 + "\n")
    json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
