#!/usr/bin/env python3
"""Builds timelines.html from the per-read CSVs that scope-merge.py writes.

usage: make-timelines.py DATA_DIR OUT.html

DATA_DIR holds tl-irq.reads.csv, tl-irq-gap20.reads.csv, tl-poll.reads.csv and
tl-poll-gap20.reads.csv (run-traced.sh OUT_PREFIX writes OUT_PREFIX.reads.csv).
Every time in those files is nanoseconds after hipFileRead was called.
"""
import csv
import html
import statistics
import sys

data_dir, out_path = sys.argv[1:3]


def load(name):
    with open(f"{data_dir}/{name}.reads.csv") as f:
        rows = []
        for r in csv.DictReader(f):
            row = {k: (float(v) if v != "" else None) for k, v in r.items()}
            row["last_data"] = (row["last_data_low"] + row["last_data_high"]) / 2
            rows.append(row)
        return rows


def medians(rows):
    keys = ("cmd_setup", "first_data", "last_data", "irq", "complete", "ioctl_return", "returned")
    out = {}
    for k in keys:
        values = [r[k] for r in rows if r[k] is not None]
        out[k] = statistics.median(values) / 1000 if values else None
    out["n"] = len(rows)
    return out


irq, irq_gap, poll, poll_gap = (load(n) for n in ("tl-irq", "tl-irq-gap20", "tl-poll", "tl-poll-gap20"))
irq_late = [r for r in irq if r["last_data_low"] > r["complete"]]
scenarios = [
    ("Interrupts, reads back to back", "the usual case", medians(irq)),
    ("Interrupts, back to back, slow data", f"the {len(irq_late)} reads of {len(irq)} proven late", medians(irq_late)),
    ("Interrupts, 20 µs idle before each read", "every read", medians(irq_gap)),
    ("Polled, reads back to back", "the usual case", medians(poll)),
    ("Polled, 20 µs idle before each read", "every read", medians(poll_gap)),
]

# Gap sweep, ASPM disabled, 20,000 reads per point (from gapsweep.sh)
GAPS = [0, 2, 5, 10, 15, 20, 30, 50, 100, 200, 500, 1000]
SWEEP = {
    "MTR": ([9.57, 9.61, 9.57, 13.93, 13.74, 13.91, 13.83, 13.75, 13.80, 13.87, 14.06, 14.67],
            [2, 44, 689, 1910, 0, 0, 0, 0, 0, 0, 0, 0]),
    "WD": ([13.06, 13.07, 20.37, 19.98, 17.68, 17.85, 17.73, 17.95, 17.88, 18.01, 18.15, 18.71],
           [2414, 106, 7330, 5008, 0, 3, 1, 0, 1, 1, 0, 6074]),
}

parts = []
tip = lambda text: f' data-tip="{html.escape(text, quote=True)}"'

# ---------------------------------------------------------------- chart 1
W, LEFT, RIGHT, TOP, ROW = 980, 270, 950, 44, 88


def swimlanes(scenarios, X_MAX, step):
  x = lambda us: LEFT + (RIGHT - LEFT) * us / X_MAX
  H = TOP + ROW * len(scenarios) + 34
  if True:
    svg = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Timeline of one 4 KiB read in five cases">']
    for tick in range(0, int(X_MAX) + 1, step):
        svg.append(f'<line class="grid" x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="{TOP - 8}" y2="{H - 30}"/>')
        svg.append(f'<text class="axis" x="{x(tick):.1f}" y="{H - 14}" text-anchor="middle">{tick}</text>')
    svg.append(f'<text class="axis" x="{RIGHT}" y="{H - 0.5}" text-anchor="end">µs after hipFileRead is called</text>')
    for i, (title, sub, m) in enumerate(scenarios):
        y = TOP + i * ROW
        seen = m["irq"] if m["irq"] is not None else m["complete"]
        svg.append(f'<text class="label" x="0" y="{y + 14}">{html.escape(title)}</text>')
        svg.append(f'<text class="sub" x="0" y="{y + 31}">{html.escape(sub)}</text>')
        svg.append(f'<text class="lane" x="{LEFT - 8}" y="{y + 12}" text-anchor="end">host</text>')
        svg.append(f'<text class="lane" x="{LEFT - 8}" y="{y + 36}" text-anchor="end">VRAM</text>')

        def bar(a, b, cls, text, yy=y + 2):
            width = max(x(b) - x(a) - 2, 3)
            svg.append(f'<rect class="{cls}" x="{x(a) + 1:.1f}" y="{yy}" width="{width:.1f}" height="14" rx="3"{tip(text)}/>')

        bar(0, m["cmd_setup"], "host", f"{title}: host software before the drive starts, 0 to {m['cmd_setup']:.1f} µs")
        bar(m["cmd_setup"], seen, "wait", f"{title}: waiting for the drive, {m['cmd_setup']:.1f} to {seen:.1f} µs")
        bar(seen, m["returned"], "host",
            f"{title}: host software after the completion, {seen:.1f} to {m['returned']:.1f} µs "
            f"(completion processed at {m['complete']:.1f}, ioctl returns at {m['ioctl_return']:.1f})")
        bar(m["first_data"], max(m["last_data"], m["first_data"]), "vram",
            f"{title}: new data becomes readable in VRAM from {m['first_data']:.1f} to {m['last_data']:.1f} µs", y + 26)
        # The moment the CPU has the completion
        cx = x(m["complete"])
        svg.append(f'<line class="mark" x1="{cx:.1f}" x2="{cx:.1f}" y1="{y - 3}" y2="{y + 45}"{tip(f"{title}: the CPU has the completion at {m["complete"]:.1f} µs")}/>')
        if i == 0:
            svg.append(f'<text class="note" x="{cx + 5:.1f}" y="{y - 8}">CPU has the completion</text>')
            svg.append(f'<text class="note" x="{x(m["returned"]) + 6:.1f}" y="{y + 13}">hipFileRead returns</text>')
        delta = m["last_data"] - m["complete"]
        word = "before" if delta < 0 else "after"
        end = max(x(m["last_data"]), x(m["first_data"]) + 3)
        anchor, lx = ("end", end) if end > 690 else ("start", x(m["first_data"]) + 1)
        svg.append(f'<text class="value" x="{lx:.1f}" y="{y + 58}" text-anchor="{anchor}">'
                   f'all data in VRAM {abs(delta):.1f} µs {word} the completion</text>')
    svg.append("</svg>")
    return "\n".join(svg)


parts.append(("chart1", swimlanes(scenarios, 20.0, 2)))
sized = []
for label, suffix in (("4 KiB", ""), ("8 KiB", "-8k"), ("16 KiB", "-16k")):
    for case, name in (("Polled, back to back", "tl-poll"), ("Polled, 20 µs idle", "tl-poll-gap20"),
                       ("Interrupts, 20 µs idle", "tl-irq-gap20")):
        rows = load(name + suffix)
        sized.append((f"{label}: {case.lower()}", f"{len(rows):,} reads", medians(rows)))
chart4 = swimlanes(sized, 26.0, 2)

# ---------------------------------------------------------------- chart 2
PW, PH = 470, 250


def sweep_panel(name, values, late_values):
    px = lambda i: 52 + (PW - 72) * i / (len(GAPS) - 1)
    lo, hi = 8.0, 22.0
    py = lambda v: 20 + 120 * (hi - v) / (hi - lo)
    s = [f'<svg viewBox="0 0 {PW} {PH}" role="img" aria-label="{name}: when data arrives against the idle gap">']
    for v in (10, 14, 18, 22):
        s.append(f'<line class="grid" x1="48" x2="{PW - 12}" y1="{py(v):.1f}" y2="{py(v):.1f}"/>')
        s.append(f'<text class="axis" x="42" y="{py(v) + 4:.1f}" text-anchor="end">{v}</text>')
    pts = " ".join(f"{px(i):.1f},{py(v):.1f}" for i, v in enumerate(values))
    s.append(f'<polyline class="line" points="{pts}"/>')
    for i, v in enumerate(values):
        s.append(f'<circle class="dot" cx="{px(i):.1f}" cy="{py(v):.1f}" r="4"{tip(f"{name}, {GAPS[i]} µs idle: first data {v:.1f} µs after the call")}/>')
    s.append(f'<text class="value" x="{px(0) + 8:.1f}" y="{py(values[0]) + 16:.1f}">{values[0]:.1f} µs</text>')
    s.append(f'<text class="value" x="{px(len(GAPS) - 2):.1f}" y="{py(values[-2]) - 10:.1f}" text-anchor="middle">{values[-2]:.1f} µs</text>')
    s.append(f'<text class="lane" x="48" y="12">first data readable, µs after the call</text>')
    top = 8000
    by = lambda v: 222 - 50 * min(v, top) / top
    s.append(f'<text class="lane" x="48" y="158">reads proven late, of 20,000</text>')
    s.append(f'<line class="grid" x1="48" x2="{PW - 12}" y1="222" y2="222"/>')
    for i, v in enumerate(late_values):
        if v:
            s.append(f'<rect class="latebar" x="{px(i) - 8:.1f}" y="{by(v):.1f}" width="16" height="{222 - by(v):.1f}" rx="3"{tip(f"{name}, {GAPS[i]} µs idle: {v} of 20,000 reads proven late")}/>')
        s.append(f'<text class="axis" x="{px(i):.1f}" y="238" text-anchor="middle">{GAPS[i]}</text>')
    for i, v in enumerate(late_values):
        if v >= 1000:
            s.append(f'<text class="value" x="{px(i):.1f}" y="{by(v) - 4:.1f}" text-anchor="middle">{v:,}</text>')
    s.append(f'<text class="axis" x="{PW - 12}" y="{PH - 0.5}" text-anchor="end">idle time between reads, µs</text>')
    s.append("</svg>")
    return "\n".join(s)


parts.append(("chart2", "".join(
    f'<figure><figcaption>{n} drive</figcaption>{sweep_panel(n, *SWEEP[n])}</figure>' for n in ("MTR", "WD"))))

# ---------------------------------------------------------------- chart 3
LO, HI, BIN = -8.0, 6.0, 0.25
NB = int((HI - LO) / BIN)


def hist_panel(title, rows):
    counts = [0] * NB
    after = 0
    for r in rows:
        d = (r["last_data"] - r["complete"]) / 1000
        if r["last_data_low"] > r["complete"]:
            after += 1
        b = int((d - LO) / BIN)
        if 0 <= b < NB:
            counts[b] += 1
    peak = max(counts)
    hx = lambda us: 16 + (PW - 32) * (us - LO) / (HI - LO)
    s = [f'<svg viewBox="0 0 {PW} 190" role="img" aria-label="{html.escape(title)}">']
    s.append(f'<line class="grid" x1="16" x2="{PW - 16}" y1="150" y2="150"/>')
    for b, c in enumerate(counts):
        if c:
            h = 120 * c / peak
            a = LO + b * BIN
            s.append(f'<rect class="vram" x="{hx(a) + 1:.1f}" y="{150 - h:.1f}" width="{hx(a + BIN) - hx(a) - 2:.1f}" height="{h:.1f}" rx="2"'
                     f'{tip(f"{title}: {c:,} reads had all their data {a:+.2f} to {a + BIN:+.2f} µs from the completion")}/>')
    s.append(f'<line class="mark" x1="{hx(0):.1f}" x2="{hx(0):.1f}" y1="14" y2="150"/>')
    s.append(f'<text class="note" x="{hx(0) + 5:.1f}" y="22">CPU has the completion</text>')
    for v in range(-8, 7, 2):
        s.append(f'<text class="axis" x="{hx(v):.1f}" y="166" text-anchor="middle">{v:+d}</text>')
    s.append(f'<text class="axis" x="{PW - 16}" y="186" text-anchor="end">all data in VRAM, µs from the completion</text>')
    s.append(f'<text class="value" x="16" y="22">{100 * after / len(rows):.1f}% proven after</text>')
    s.append("</svg>")
    return f'<figure><figcaption>{html.escape(title)}</figcaption>{"".join(s)}</figure>'


parts.append(("chart3", "".join(hist_panel(t, r) for t, r in (
    ("Interrupts, back to back", irq), ("Interrupts, 20 µs idle", irq_gap),
    ("Polled, back to back", poll), ("Polled, 20 µs idle", poll_gap)))))

sized_rows_html = "".join(
    f"<tr><td>{html.escape(t)}</td><td>{m['n']:,}</td><td>{m['cmd_setup']:.2f}</td><td>{m['first_data']:.2f}</td>"
    f"<td>{m['last_data']:.2f}</td><td>{'' if m['irq'] is None else format(m['irq'], '.2f')}</td><td>{m['complete']:.2f}</td>"
    f"<td>{m['ioctl_return']:.2f}</td><td>{m['returned']:.2f}</td></tr>" for t, _, m in sized)
rows_html = "".join(
    f"<tr><td>{html.escape(t)}</td><td>{m['n']:,}</td><td>{m['cmd_setup']:.2f}</td><td>{m['first_data']:.2f}</td>"
    f"<td>{m['last_data']:.2f}</td><td>{'' if m['irq'] is None else format(m['irq'], '.2f')}</td><td>{m['complete']:.2f}</td>"
    f"<td>{m['ioctl_return']:.2f}</td><td>{m['returned']:.2f}</td></tr>" for t, _, m in scenarios)

# ---------------------------------------------------------------- chart 5
# Reads of five sizes interleaved in one run, so that all share one clock fix (oneshot.sh, shot-merge.py).
# Times are after the NVMe command was set up.
SIZES = (4096, 8192, 16384, 32768, 65536)


def shots(name, idle):
    out = {}
    with open(f"{data_dir}/oneshot/{name}.shots.csv") as f:
        for r in csv.DictReader(f):
            if idle and float(r["idle_before_ns"]) < 500_000:
                continue
            out.setdefault(int(r["size"]), []).append(r)
    result = {}
    for size, rows in out.items():
        med = lambda key: statistics.median(float(r[key]) for r in rows if r[key] != "") / 1000
        pages = [med(f"chunk{k}") for k in range(size // 4096)]
        result[size] = {"n": len(rows), "first": med("first_data"), "last": med("last_data"), "complete": med("complete"),
                        "gap": statistics.median(float(r["complete"]) - float(r["last_data"]) for r in rows) / 1000,
                        "after": sum(1 for r in rows if float(r["last_low"]) > float(r["complete"])), "pages": pages}
    return result


shot_runs = [("Back to back", shots("mix-b2b-poll", False)),
             ("20 µs idle (spinning), then one read", shots("mix-gap20-poll", False)),
             ("1 ms idle (spinning), then one read", shots("mix-spin1-poll", True)),
             ("100 ms idle (spinning), then one read", shots("mix-spin100-poll", True)),
             ("5 ms idle (sleeping), then one read", shots("mix-idle5-poll", True)),
             ("100 ms idle (sleeping), then one read", shots("mix-idle100-poll", True)),
             ("1 s idle (sleeping), then one read", shots("mix-idle1000-poll", True))]


def pages_chart(first, second, X_MAX=44.0, ROW5=74):
    x = lambda us: LEFT + (RIGHT - LEFT) * us / X_MAX
    H = TOP + ROW5 * len(SIZES) + 34
    svg = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="When each 4 KiB page of a read becomes readable in VRAM">']
    for tick in range(0, int(X_MAX) + 1, 4):
        svg.append(f'<line class="grid" x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="{TOP - 8}" y2="{H - 30}"/>')
        svg.append(f'<text class="axis" x="{x(tick):.1f}" y="{H - 14}" text-anchor="middle">{tick}</text>')
    svg.append(f'<text class="axis" x="{RIGHT}" y="{H - 0.5}" text-anchor="end">µs after the NVMe command is set up</text>')
    for i, size in enumerate(SIZES):
        y = TOP + i * ROW5
        svg.append(f'<text class="label" x="0" y="{y + 14}">{size // 1024} KiB read</text>')
        svg.append(f'<text class="sub" x="0" y="{y + 31}">{size // 4096} page{"s" if size > 4096 else ""}</text>')
        for lane, (name, run, cls) in enumerate(((first[0], first[1], "pb"), (second[0], second[1], "pi"))):
            m = run[size]
            yy = y + 9 + lane * 24
            svg.append(f'<text class="lane" x="{LEFT - 8}" y="{yy + 4}" text-anchor="end">{"back to back" if lane == 0 else "lone read after idle"}</text>')
            svg.append(f'<line class="grid" x1="{x(m["pages"][0]):.1f}" x2="{x(m["pages"][-1]):.1f}" y1="{yy}" y2="{yy}"/>')
            for k, t in enumerate(m["pages"]):
                svg.append(f'<circle class="{cls}" cx="{x(t):.1f}" cy="{yy}" r="5"'
                           f'{tip(f"{size // 1024} KiB, {name.lower()}: page {k + 1} readable at {t:.2f} µs")}/>')
            cx = x(m["complete"])
            svg.append(f'<line class="mark" x1="{cx:.1f}" x2="{cx:.1f}" y1="{yy - 9}" y2="{yy + 9}"'
                       f'{tip(f"{size // 1024} KiB, {name.lower()}: the CPU has the completion at {m["complete"]:.2f} µs")}/>')
            word = "before" if m["gap"] > 0 else "after"
            svg.append(f'<text class="value" x="{max(cx, x(m["last"]) + 5) + 7:.1f}" y="{yy + 4}">'
                       f'last data {abs(m["gap"]):.1f} µs {word}</text>')
            if i == 0 and lane == 0:
                svg.append(f'<text class="note" x="{cx:.1f}" y="{yy - 14}" text-anchor="middle">CPU has the completion</text>')
    svg.append("</svg>")
    return "\n".join(svg)


chart5 = pages_chart(shot_runs[0], shot_runs[3])


def shot_table(title, key, fmt):
    head = "".join(f"<th>{size // 1024} KiB</th>" for size in SIZES)
    body = "".join(f"<tr><td>{html.escape(name)}</td>" + "".join(f"<td>{fmt(run[size][key])}</td>" for size in SIZES) + "</tr>"
                   for name, run in shot_runs)
    return f"<table><tr><th>{html.escape(title)}</th>{head}</tr>{body}</table>"


shot_tables = (shot_table("First data readable (µs after command setup)", "first", lambda v: f"{v:.2f}")
               + shot_table("Completion at the CPU (µs after command setup)", "complete", lambda v: f"{v:.2f}")
               + shot_table("Last data to completion (µs; negative: data after the completion)", "gap", lambda v: f"{v:+.2f}")
               + shot_table("Reads", "n", lambda v: f"{v:,}"))

page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>hipFileRead: when the data reaches VRAM</title>
<style>
.viz-root {{ color-scheme: light; --surface: #ffffff; --text: #191919; --text2: #666666; --grid: #e6e6e6;
  --host: #257de0; --vram: #f47230; --wait: #d9d9d9; --drive: #00b894; }}
@media (prefers-color-scheme: dark) {{ .viz-root {{ color-scheme: dark; --surface: #191919; --text: #efefef;
  --text2: #9c9c9c; --grid: #333333; --host: #338ced; --vram: #e76624; --wait: #444444; --drive: #00a888; }} }}
body {{ margin: 0; }}
.viz-root {{ background: var(--surface); color: var(--text); font: 14px/1.45 system-ui, sans-serif; padding: 28px;
  max-width: 1000px; margin: 0 auto; }}
h1 {{ font-size: 21px; margin: 0 0 4px; }} h2 {{ font-size: 16px; margin: 36px 0 2px; }}
p {{ color: var(--text2); margin: 2px 0 12px; max-width: 78ch; }}
svg {{ width: 100%; height: auto; display: block; }}
svg text {{ fill: var(--text); font: 12px system-ui, sans-serif; }}
svg .label {{ font-size: 13px; font-weight: 600; }} svg .sub, svg .lane, svg .axis {{ fill: var(--text2); font-size: 11px; }}
svg .note {{ fill: var(--text2); font-size: 11px; }} svg .value {{ font-size: 12px; }}
.grid {{ stroke: var(--grid); stroke-width: 1; }} .mark {{ stroke: var(--text); stroke-width: 2; }}
.host {{ fill: var(--host); }} .vram {{ fill: var(--vram); }} .wait {{ fill: var(--wait); }}
.line {{ fill: none; stroke: var(--drive); stroke-width: 2; stroke-linejoin: round; }}
.pb {{ fill: var(--drive); stroke: var(--surface); stroke-width: 2; }}
.pi {{ fill: var(--vram); stroke: var(--surface); stroke-width: 2; }}
.dot {{ fill: var(--drive); stroke: var(--surface); stroke-width: 2; }} .latebar {{ fill: var(--drive); }}
.legend {{ display: flex; gap: 18px; flex-wrap: wrap; color: var(--text2); font-size: 12px; margin: 6px 0 10px; }}
.legend i {{ display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }}
.grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px 24px; }}
figure {{ margin: 0; }} figcaption {{ font-weight: 600; font-size: 13px; margin-bottom: 2px; }}
table {{ border-collapse: collapse; font-size: 12px; margin-top: 8px; }} td, th {{ padding: 3px 10px; text-align: right;
  border-bottom: 1px solid var(--grid); }} td:first-child, th:first-child {{ text-align: left; }}
details {{ margin-top: 10px; color: var(--text2); }}
#tip {{ position: fixed; pointer-events: none; background: var(--text); color: var(--surface); padding: 5px 8px;
  border-radius: 4px; font-size: 12px; max-width: 320px; display: none; z-index: 2; }}
[data-tip]:hover {{ opacity: 0.8; }}
</style></head><body><div class="viz-root">
<h1>hipFileRead: when the data reaches VRAM, and when the CPU hears about it</h1>
<p>Reads from the MTR drive into RX 9070 VRAM on snoc-think, timed with the GPU wall clock (scrubber kernel)
and the kernel's NVMe trace on one time base. Medians; tracing adds about 2.5 µs to each read.</p>

<h2>1. After an idle gap, the completion reaches the CPU before the data reaches VRAM</h2>
<p>Back to back, the data is in VRAM a few microseconds before the CPU has the completion. After 20 µs of idle the
drive is just as fast, but its data is readable about 4.5 µs later, and so arrives after the completion. With
interrupts, the host software that runs after the completion hides this from the caller; with polling it does not.</p>
<div class="legend"><span><i style="background:var(--host)"></i>host software</span>
<span><i style="background:var(--wait)"></i>host waiting for the drive</span>
<span><i style="background:var(--vram)"></i>new data becoming readable in VRAM</span>
<span><i style="background:var(--text);width:2px"></i>CPU has the completion</span></div>
{parts[0][1]}
<details><summary>Table of the medians (µs after the call)</summary><table>
<tr><th>Case</th><th>Reads</th><th>Command set up</th><th>First data</th><th>All data</th><th>Interrupt</th>
<th>Completion</th><th>ioctl returns</th><th>hipFileRead returns</th></tr>{rows_html}</table></details>

<h2>2. The delay switches on once reads are about 10 µs apart</h2>
<p>20,000 reads per point, ASPM disabled. The data arrives about 4.3 µs later once the gap passes 10 µs, and stays
there. The late returns cluster where the gap is 5 to 10 µs.</p>
<div class="grid2">{parts[1][1]}</div>

<h2>3. Where the data lands relative to the completion, read by read</h2>
<p>Each bar counts reads by when their last byte became readable, measured from the moment the CPU had the
completion. Each read's time is known to about ±1.7 µs, so "proven after" counts only reads where the whole
uncertainty is to the right of the line.</p>
<div class="grid2">{parts[2][1]}</div>

<h2>4. Larger reads: the tail of the data is on time, so the delay is covered</h2>
<p>After an idle gap only the start of the data is held back; the last bytes arrive when they would have anyway.
A 4 KiB read is all start. At 8 KiB a polled read still returns about 1.5 µs before its data. At 16 KiB the last
page leaves the drive after the delay is over, so all data is in VRAM before the completion; the first page is still
late (chart 5). Each case here is its own run, and runs differ by up to about ±0.5 µs in clock alignment.</p>
<div class="legend"><span><i style="background:var(--host)"></i>host software</span>
<span><i style="background:var(--wait)"></i>host waiting for the drive</span>
<span><i style="background:var(--vram)"></i>new data becoming readable in VRAM</span>
<span><i style="background:var(--text);width:2px"></i>CPU has the completion</span></div>
{chart4}
<details><summary>Table of the medians (µs after the call)</summary><table>
<tr><th>Case</th><th>Reads</th><th>Command set up</th><th>First data</th><th>All data</th><th>Interrupt</th>
<th>Completion</th><th>ioctl returns</th><th>hipFileRead returns</th></tr>{sized_rows_html}</table></details>
<table><tr><th>Untraced, 50,000 reads each, 20 µs idle</th><th>4 KiB</th><th>8 KiB</th><th>16 KiB</th></tr>
<tr><td>Polled: reads that returned before their data (scrubber)</td><td>49,727</td><td>49,411</td><td>0</td></tr>
<tr><td>Polled: stale first looks by a GPU kernel (flag watcher)</td><td>49,770</td><td>0</td><td>0</td></tr>
<tr><td>Interrupts: reads that returned before their data</td><td>0</td><td>1</td><td>0</td></tr>
<tr><td>hipFileRead duration, polled / interrupts (µs)</td><td>11.4 / 15.2</td><td>12.2 / 15.8</td><td>18.4 / 22.0</td></tr>
</table>

<h2>5. One clock, every size: only the head of the data is held, the completion does not move</h2>
<p>Polled reads of 4 to 64 KiB interleaved in one run, so every size shares one clock alignment. Each dot is the moment
one 4 KiB page became readable in VRAM. Back to back, the last page is readable 1.0 to 1.3 µs before the CPU has the
completion at every size. A lone read after 100 ms of idle (CPU kept awake) completes at the same time, but its first
data is readable about 4.5 µs later, with everything due in the meantime appearing at once. Pages
arriving after that are on time. Reads of 16 KiB and more show a pause after their first page, which is why their
last page is unaffected. Everything here is seen at the GPU (pages) or the CPU (completion); nothing is measured at
the drive or on the route between the two root complexes.</p>
<div class="legend"><span><i style="background:var(--drive)"></i>page readable in VRAM, back to back</span>
<span><i style="background:var(--vram)"></i>page readable in VRAM, lone read after 100 ms idle</span>
<span><i style="background:var(--text);width:2px"></i>CPU has the completion</span></div>
{chart5}
<details open><summary>Medians for every idle length tried</summary>{shot_tables}
<p>Sleeping idles add about 7 µs to the whole read, data and completion alike: that is the CPU waking, not the drive.
ASPM was off for these runs. With ASPM on, a lone 4 KiB read after 100 ms took 184 µs, and its data was still
1.5 µs after the completion.</p></details>
</div><div id="tip"></div>
<script>
const tip = document.getElementById('tip');
document.addEventListener('mousemove', e => {{
  const t = e.target.closest('[data-tip]');
  if (!t) {{ tip.style.display = 'none'; return; }}
  tip.textContent = t.dataset.tip; tip.style.display = 'block';
  tip.style.left = Math.min(e.clientX + 14, innerWidth - 340) + 'px'; tip.style.top = (e.clientY + 16) + 'px';
}});
</script></body></html>
"""
with open(out_path, "w") as f:
    f.write(page)
print(f"wrote {out_path}")
for title, sub, m in scenarios:
    print(f"{title:42s} n={m['n']:6d} cmd {m['cmd_setup']:.2f} first {m['first_data']:.2f} all {m['last_data']:.2f} "
          f"irq {m['irq'] if m['irq'] is None else round(m['irq'], 2)} complete {m['complete']:.2f} returned {m['returned']:.2f}")
