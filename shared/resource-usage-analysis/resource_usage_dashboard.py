#!/usr/bin/env python3
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Generate one self-contained, interactive HTML dashboard for a resource-usage
report: either a single commit's snapshot, or a baseline-vs-branch comparison
with both commits' data embedded in the same file (comparison view on top, an
in-page toggle to inspect either commit's own kernels below). See
resource_usage_to_csv.py / resource_usage_diff.py.

No external JS/CSS, no build step -- double-click the output file to view it.

Usage:
    python3 resource_usage_dashboard.py \\
        --baseline-csv res-abc123.csv --baseline-commit abc123 \\
        --out dashboard.html

    python3 resource_usage_dashboard.py \\
        --baseline-csv res-abc123.csv --baseline-commit abc123 \\
        --branch-csv   res-def456.csv --branch-commit def456 \\
        --diff-csv res_diff_VGPRs.csv \\
        --out dashboard.html
"""

import argparse
import csv
import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import resource_usage_diff as rud  # reuse NUMERIC_COLS/labels/colors/to_num --

# keeps dashboard numbers in lockstep with the existing CSV/PNG report instead
# of a second, possibly-drifting implementation of the same matching logic.

NUMERIC_COLS = rud.NUMERIC_COLS
REPORT_COLS = rud.REPORT_COLS
RESOURCE_LABELS = rud.RESOURCE_LABELS
OCC_COL = rud.OCC_COL
OCC_LABEL = rud.OCC_LABEL
to_num = rud.to_num


def script_json(obj):
    """JSON to embed in a <script> element. '<' only occurs inside JSON
    strings, where \\u003c means the same, so no value (e.g. a demangled
    name from a CSV) can close the element or open a comment in it."""
    return json.dumps(obj, separators=(",", ":")).replace("<", "\\u003c")


def load_kernels(csv_path: Path):
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def compute_stats(rows):
    stats = {"kernel_count": len(rows)}
    for col in NUMERIC_COLS:
        # Kernels without a value (see resource_usage_diff.py) are left out.
        vals = [v for v in (rud.num_or_none(r.get(col)) for r in rows) if v is not None]
        stats[col] = {
            "max": max(vals) if vals else 0,
            "avg": round(sum(vals) / len(vals), 1) if vals else 0,
        }
    stats["spill_count"] = sum(
        1
        for r in rows
        if to_num(r.get("SGPRsSpill", 0)) > 0 or to_num(r.get("VGPRsSpill", 0)) > 0
    )
    stats["dynamic_stack_count"] = sum(
        1 for r in rows if r.get("DynamicStack") == "True"
    )
    return stats


def load_diff_rows(diff_csv_path: Path):
    """Read an already-generated res_diff_<Column>.csv (see resource_usage_diff.py).

    write_csv() there writes the same row set/fields for every --sort-by choice
    (only row order differs), so any one of the 8 per-metric CSVs carries the
    full multi-metric diff data -- metric selection in the dashboard is a
    client-side re-sort/re-color over this single embedded dataset, not 8
    separate fetches.
    """
    with open(diff_csv_path, newline="") as f:
        return list(csv.DictReader(f))


def render_stat_cards(stats):
    def card(label, value):
        return f'<div class="stat-card"><div class="stat-value">{value}</div><div class="stat-label">{html.escape(label)}</div></div>'

    cards = [
        card("Kernels", stats["kernel_count"]),
        card("Max VGPRs", stats["VGPRs"]["max"]),
        card("Max SGPRs", stats["TotalSGPRs"]["max"]),
        card("Avg Occupancy [waves/SIMD]", stats[OCC_COL]["avg"]),
        card("Kernels with spills", stats["spill_count"]),
        card("Kernels with dynamic stack", stats["dynamic_stack_count"]),
    ]
    return f'<div class="stat-grid">{"".join(cards)}</div>'


NOTES_HTML = f"""
<section class="notes">
  <h2>Reading this report</h2>
  <p><strong>{html.escape(OCC_LABEL)}</strong> is not an independent resource: it is the
  compiler's resident-wavefront count per SIMD, capped by whichever of the VGPR file, the
  SGPR file, or the LDS budget is tightest for that specific kernel. It can move in a
  different direction than any single resource column -- e.g. VGPRs can go up while
  occupancy also goes up, if the same change relieves LDS or SGPR pressure instead.</p>
  <p><strong>Dynamic stack</strong> is a boolean compiler remark (does this kernel need a
  dynamically-sized stack frame), not a resource count -- a kernel gaining one is a real
  codegen change worth noticing even when register/spill counts don't move.</p>
__PROJECT_NOTES__
</section>
"""

PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  :root {{
    --surface-1:    #fcfcfb;
    --surface-page: #f9f9f7;
    --surface-panel:#f4f4f2;
    --ink-primary:  #0b0b0b;
    --ink-secondary:#52514e;
    --ink-muted:    #898781;
    --gridline:     #e1e0d9;
    --accent:       #2a78d6;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --surface-1:    #1a1a19;
      --surface-page: #0d0d0d;
      --surface-panel:#242422;
      --ink-primary:  #ffffff;
      --ink-secondary:#c3c2b7;
      --ink-muted:    #898781;
      --gridline:     #2c2c2a;
      --accent:       #3987e5;
    }}
  }}
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: var(--surface-page);
    color: var(--ink-primary);
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    font-size: 14px;
    padding: 24px;
  }}
  .dash-root {{ max-width: 1800px; margin: 0 auto; }}
  header {{
    background: var(--surface-1);
    border-radius: 8px;
    padding: 20px 24px;
    margin-bottom: 16px;
  }}
  header h1 {{ font-size: 18px; margin-bottom: 4px; }}
  header .sub {{ color: var(--ink-secondary); font-size: 13px; }}
  section {{
    background: var(--surface-1);
    border-radius: 8px;
    padding: 20px 24px;
    margin-bottom: 16px;
  }}
  section h2 {{ font-size: 14px; margin-bottom: 12px; }}
  .stat-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; }}
  .stat-card {{ background: var(--surface-panel); border-radius: 6px; padding: 12px 14px; }}
  .stat-value {{ font-size: 22px; font-weight: 700; }}
  .stat-label {{ font-size: 11px; color: var(--ink-secondary); margin-top: 2px; }}
  select, input[type=text] {{
    font: inherit; color: var(--ink-primary); background: var(--surface-panel);
    border: 1px solid var(--gridline); border-radius: 4px; padding: 6px 10px;
  }}
  .controls {{ display: flex; gap: 10px; align-items: center; margin: 14px 0; flex-wrap: wrap; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--gridline); }}
  th {{ cursor: pointer; color: var(--ink-secondary); font-weight: 600; user-select: none; }}
  th:hover {{ color: var(--ink-primary); }}
  th.sorted {{ color: var(--ink-primary); }}
  th.sorted::after {{ content: " \\25BC"; font-size: 10px; }}
  th.sorted.asc::after {{ content: " \\25B2"; }}
  tbody tr:hover {{ background: var(--surface-panel); }}
  .scroll-box {{ max-height: 520px; overflow-y: auto; border: 1px solid var(--gridline); border-radius: 6px; }}
  .scroll-box table thead th {{ position: sticky; top: 0; background: var(--surface-1); z-index: 1; }}
  .scroll-box table {{ margin: 0; }}
  .notes p {{ color: var(--ink-secondary); font-size: 13px; line-height: 1.5; margin-bottom: 10px; }}
  .commit-toggle {{ display: flex; gap: 8px; margin-bottom: 16px; }}
  .commit-toggle button {{
    font: inherit; padding: 8px 16px; border-radius: 6px; border: 1px solid var(--gridline);
    background: var(--surface-panel); color: var(--ink-secondary); cursor: pointer;
  }}
  .commit-toggle button.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  .diff-summary {{ color: var(--ink-secondary); font-size: 13px; margin-bottom: 10px; }}
  .legend {{ color: var(--ink-secondary); font-size: 12px; margin-bottom: 10px; }}
</style>
</head>
<body>
<div class="dash-root">
  <header>
    <h1>{title}</h1>
    <div class="sub">{arch} / {build_config}</div>
  </header>
  {notes}
  {comparison_section}
  {call_tree_section}
  <section class="commit-section">
    {commit_toggle}
    <div id="commitStats"></div>
    <div class="table-section">
      <h2>All kernels</h2>
      <p class="legend">Click a column header to sort.</p>
      <div class="controls">
        <input type="text" id="searchBox" placeholder="Filter by kernel name...">
      </div>
      <div class="scroll-box">
        <table id="kernelTable">
          <thead><tr></tr></thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </section>
</div>
<script>
const KERNELS_BY_COMMIT = {kernels_by_commit_json};
const STATS_HTML_BY_COMMIT = {stats_html_by_commit_json};
const METRICS = {metrics_json};
const OCC_COL = "{occ_col}";
const COLOR_GOOD = "{color_good}", COLOR_BAD = "{color_bad}", COLOR_NEUTRAL = "#3a3f44";
const COLOR_UNKNOWN = "#8a8780";
const DIFF_ROWS = {diff_rows_json};

function toNum(v) {{ const n = parseInt(v, 10); return isNaN(n) ? 0 : n; }}
function deltaColor(metric, delta) {{
  if (delta === 0) return COLOR_NEUTRAL;
  const worse = metric !== OCC_COL ? delta > 0 : delta < 0;
  return worse ? COLOR_BAD : COLOR_GOOD;
}}

// --- commit toggle (per-commit section) -----------------------------------
let activeCommit = Object.keys(KERNELS_BY_COMMIT)[0];

function setActiveCommit(commit) {{
  activeCommit = commit;
  document.querySelectorAll(".commit-toggle button").forEach(b => {{
    b.classList.toggle("active", b.dataset.commit === commit);
  }});
  document.getElementById("commitStats").innerHTML = STATS_HTML_BY_COMMIT[commit];
  renderTable();
}}

document.querySelectorAll(".commit-toggle button").forEach(b => {{
  b.addEventListener("click", () => setActiveCommit(b.dataset.commit));
}});

// --- sortable / filterable kernel table (active commit only) -------------
const COLUMNS = ["demangled_name", ...METRICS.map(m => m.key), "DynamicStack"];
const HEAD_LABELS = ["Kernel", ...METRICS.map(m => m.label), "Dyn. Stack"];
let sortCol = METRICS[0].key, sortDesc = true;

function renderTable() {{
  const filter = document.getElementById("searchBox").value.toLowerCase();
  const kernels = KERNELS_BY_COMMIT[activeCommit];
  const rows = kernels.filter(k => k.demangled_name.toLowerCase().includes(filter));
  rows.sort((a, b) => {{
    const av = sortCol === "demangled_name" || sortCol === "DynamicStack" ? a[sortCol] : toNum(a[sortCol]);
    const bv = sortCol === "demangled_name" || sortCol === "DynamicStack" ? b[sortCol] : toNum(b[sortCol]);
    if (av < bv) return sortDesc ? 1 : -1;
    if (av > bv) return sortDesc ? -1 : 1;
    return 0;
  }});
  const tbody = document.querySelector("#kernelTable tbody");
  tbody.textContent = "";
  for (const k of rows) {{
    const tr = document.createElement("tr");
    for (const col of COLUMNS) {{
      const td = document.createElement("td");
      td.textContent = k[col] ?? "";
      tr.appendChild(td);
    }}
    tbody.appendChild(tr);
  }}
  markSorted("kernelTable", i => COLUMNS[i] === sortCol, sortDesc);
}}

function markSorted(tableId, isSorted, desc) {{
  document.querySelectorAll(`#${{tableId}} thead th`).forEach((th, i) => {{
    const on = isSorted(i);
    th.classList.toggle("sorted", on);
    th.classList.toggle("asc", on && !desc);
  }});
}}

function buildHeader() {{
  const tr = document.querySelector("#kernelTable thead tr");
  tr.textContent = "";
  COLUMNS.forEach((col, i) => {{
    const th = document.createElement("th");
    th.textContent = HEAD_LABELS[i];
    th.addEventListener("click", () => {{
      if (sortCol === col) sortDesc = !sortDesc; else {{ sortCol = col; sortDesc = true; }}
      renderTable();
    }});
    tr.appendChild(th);
  }});
}}

document.getElementById("searchBox").addEventListener("input", renderTable);

buildHeader();
setActiveCommit(activeCommit);

// --- comparison table (baseline vs branch, all kernels, no top-N cap) ----
if (DIFF_ROWS.length) {{
  let diffMetric = METRICS[0].key;
  // diffSort.key: "name" | "status" | "delta:<metric>" (|change|, sign ignored)
  //               | "dynstack" (flips first)
  let diffSort = {{ key: "delta:" + diffMetric, desc: true }};
  const DIFF_COLUMNS = ["demangled_name", "status"];
  const DIFF_HEAD_LABELS = ["Kernel", "Status"];
  const DIFF_SORT_KEYS = ["name", "status", ...METRICS.map(m => "delta:" + m.key), "dynstack"];
  const DIFF_ALL_LABELS = [...DIFF_HEAD_LABELS, ...METRICS.map(m => m.label), "Dyn. Stack"];
  const stackFlipped = r => r.DynamicStack_changed === "True";
  // A kernel on both sides with this metric on one side only: its change is unknown.
  const unknownDelta = (r, m) => r.status === "common" && r[m + "_delta"] === "";

  function diffSortValue(r, key) {{
    if (key === "name") return r.demangled_name;
    if (key === "status") return r.status;
    if (key === "dynstack") return stackFlipped(r) ? 1 : 0;
    const [kind, m] = key.split(":");
    return Math.abs(toNum(r[m + "_delta"]));  // magnitude of change, sign ignored
  }}

  function diffMetricPicker() {{
    const picker = document.getElementById("diffMetricPicker");
    for (const m of METRICS) {{
      const opt = document.createElement("option");
      opt.value = m.key; opt.textContent = m.label;
      picker.appendChild(opt);
    }}
    picker.addEventListener("change", () => {{
      diffMetric = picker.value;
      diffSort = {{ key: "delta:" + diffMetric, desc: true }};
      renderDiffTable();
    }});
  }}

  function buildDiffHeader() {{
    const tr = document.querySelector("#diffTable thead tr");
    tr.textContent = "";
    DIFF_SORT_KEYS.forEach((key, i) => {{
      const th = document.createElement("th");
      th.textContent = DIFF_ALL_LABELS[i];
      th.title = i < 2 ? "Click to sort"
        : key === "dynstack" ? "Click to sort dynamic-stack changes first; click again to reverse"
        : "Click to sort by size of change (sign ignored); click again to reverse";
      th.addEventListener("click", () => {{
        if (diffSort.key === key) diffSort.desc = !diffSort.desc;
        else diffSort = {{ key, desc: key !== "name" && key !== "status" ? true : false }};
        renderDiffTable();
      }});
      tr.appendChild(th);
    }});
  }}

  function renderDiffTable() {{
    const filter = document.getElementById("diffSearchBox").value.toLowerCase();
    const rows = DIFF_ROWS.filter(r => r.demangled_name.toLowerCase().includes(filter));
    rows.sort((a, b) => {{
      const av = diffSortValue(a, diffSort.key), bv = diffSortValue(b, diffSort.key);
      if (av < bv) return diffSort.desc ? 1 : -1;
      if (av > bv) return diffSort.desc ? -1 : 1;
      return 0;
    }});

    const changed = rows.filter(r => r.status === "common" && toNum(r[diffMetric + "_delta"]) !== 0);
    const flips = rows.filter(stackFlipped);
    const unknown = rows.filter(r => unknownDelta(r, diffMetric));
    const added = rows.filter(r => r.status === "added");
    const removed = rows.filter(r => r.status === "removed");
    document.getElementById("diffSummary").textContent =
      `${{changed.length}} changed, ${{flips.length}} dynamic-stack ` +
      `${{flips.length === 1 ? "change" : "changes"}}, ${{added.length}} added, ` +
      `${{removed.length}} removed` +
      (unknown.length ? `, ${{unknown.length}} unknown (a value on one side only)` : "") +
      ` (of ${{rows.length}} shown)`;

    const tbody = document.querySelector("#diffTable tbody");
    tbody.textContent = "";
    const cell = (tr, text, title, color) => {{
      const td = document.createElement("td");
      td.textContent = text;
      td.title = title;
      td.style.backgroundColor = color;
      td.style.color = "#fff";
      td.style.fontWeight = "600";
      tr.appendChild(td);
    }};
    for (const r of rows) {{
      const tr = document.createElement("tr");
      const nameTd = document.createElement("td"); nameTd.textContent = r.demangled_name; tr.appendChild(nameTd);
      const statusTd = document.createElement("td"); statusTd.textContent = r.status; tr.appendChild(statusTd);
      for (const m of METRICS) {{
        const bv = r[m.key + "_baseline"] || "-";
        const nv = r[m.key + "_branch"] || "-";
        if (unknownDelta(r, m.key)) {{
          cell(tr, `${{nv}} (?)`, `${{bv}} → ${{nv}}: no value on one side, so the change is unknown`,
               COLOR_UNKNOWN);
          continue;
        }}
        const delta = toNum(r[m.key + "_delta"]);
        const sign = delta > 0 ? "+" : "";
        cell(tr, `${{nv}} (${{sign}}${{delta}})`, `${{bv}} → ${{nv}}`, deltaColor(m.key, delta));
      }}
      const sb = r.DynamicStack_baseline || "-", sn = r.DynamicStack_branch || "-";
      if (stackFlipped(r)) {{
        cell(tr, `${{sb}} → ${{sn}}`, sn === "True" ? "gained a dynamic stack" : "lost its dynamic stack",
             sn === "True" ? COLOR_BAD : COLOR_GOOD);
      }} else {{
        cell(tr, r.status === "removed" ? sb : sn, `${{sb}} → ${{sn}}`, COLOR_NEUTRAL);
      }}
      tbody.appendChild(tr);
    }}
    markSorted("diffTable", i => DIFF_SORT_KEYS[i] === diffSort.key, diffSort.desc);
  }}

  document.getElementById("diffSearchBox").addEventListener("input", renderDiffTable);
  buildDiffHeader();
  diffMetricPicker();
  renderDiffTable();
}}
</script>
{call_tree_script}
</body>
</html>
"""


def render_comparison_section(diff_rows, baseline_commit, branch_commit):
    if not diff_rows:
        return ""
    return f"""
  <section class="comparison-section">
    <h2>Baseline vs Branch &mdash; {html.escape(rud.short_commit(baseline_commit, 12))} &rarr; {html.escape(rud.short_commit(branch_commit, 12))}</h2>
    <p class="legend">Each cell shows the branch value with &Delta; from baseline; background: green = improved, red = regressed, gray = unchanged (lower is better except Occupancy, where higher is better). Click a column header to sort by the size of that metric's change (branch &minus; baseline, sign ignored, so &minus;8 ranks above +6); a second click reverses the order. The dropdown does the same for the chosen metric. <strong>Dyn. Stack</strong> is red when a kernel gains a dynamic stack and green when it loses one. <strong>?</strong> marks a metric a kernel has on one side only (the CSV has no value on the other), so its change is unknown.</p>
    <div class="controls">
      <label for="diffMetricPicker">Rank by |&Delta;| of:</label>
      <select id="diffMetricPicker"></select>
      <input type="text" id="diffSearchBox" placeholder="Filter by kernel name...">
    </div>
    <div class="diff-summary" id="diffSummary"></div>
    <div class="scroll-box">
      <table id="diffTable">
        <thead><tr></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </section>
"""


def render_commit_toggle(baseline_commit, branch_commit):
    if not branch_commit:
        return ""
    b_short = rud.short_commit(baseline_commit, 12) or "baseline"
    n_short = rud.short_commit(branch_commit, 12) or "branch"
    return (
        '<div class="commit-toggle">'
        f'<button data-commit="baseline" class="active">Baseline ({html.escape(b_short)})</button>'
        f'<button data-commit="branch">Branch ({html.escape(n_short)})</button>'
        "</div>"
    )


# --- Call tree section (resource_call_tree.py json) --------------------------
# Kept out of PAGE_TEMPLATE so the JS doesn't need doubled braces; only
# __CT_DATA__ is substituted.

CALL_TREE_SECTION_HTML = """
  <section class="call-tree-section">
    <h2>Call tree</h2>
    <p class="legend">__CT_LEGEND__ <strong>Alloc</strong> = the VGPRs a wave allocates (the kernel
    descriptor's next_free_vgpr), which is what limits occupancy: from gfx90a on, AGPRs share the
    register file, so it is the arch VGPRs rounded up to 4 plus the AGPRs; gfx908 has a separate
    AGPR bank, so it is the larger of the two. A kernel can move registers between VGPRs and AGPRs
    and still shrink. Click a row to see its call tree and why it needs a dynamic stack.</p>
    <div id="ctStats"></div>
    <div class="controls">
      <input type="text" id="ctSearchBox" placeholder="Filter by kernel name...">
      <label><input type="checkbox" id="ctChangedOnly"> changed only</label>
      <span class="diff-summary" id="ctSummary"></span>
    </div>
    <div class="scroll-box">
      <table id="ctTable"><thead><tr></tr></thead><tbody></tbody></table>
    </div>
    <div id="ctDetail" class="ct-detail"></div>
    <h2 style="margin-top:20px">What keeps <code>norecurse</code> from being inferred (all kernels)</h2>
    <p class="legend">Callees that make LLVM assume recursion, and with it a dynamic stack, counted per
    call edge into a dynamic-stack kernel's call graph.</p>
    <div id="ctBlame" class="ct-cols"></div>
  </section>
"""

CALL_TREE_CSS = """
<style>
  code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
  #ctTable tbody tr { cursor: pointer; }
  #ctTable tbody tr.selected { outline: 2px solid var(--accent); outline-offset: -2px; }
  #ctTable td.peak { color: var(--ink-secondary); max-width: 520px; overflow: hidden;
                     text-overflow: ellipsis; white-space: nowrap; }
  .ct-detail:empty { display: none; }
  .ct-detail { margin-top: 16px; }
  .ct-detail-head { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-bottom: 10px; }
  .ct-detail-head h3 { font-size: 14px; word-break: break-all; }
  .ct-detail-head button, .ct-detail-head input[type=number] {
    font: inherit; padding: 4px 10px; border-radius: 4px; border: 1px solid var(--gridline);
    background: var(--surface-panel); color: var(--ink-primary); cursor: pointer; }
  .ct-detail-head input[type=number] { width: 70px; cursor: text; }
  .ct-cols { display: grid; grid-template-columns: repeat(auto-fit, minmax(560px, 1fr)); gap: 16px; }
  .ct-col { background: var(--surface-panel); border-radius: 6px; padding: 12px 14px; min-width: 0; }
  .ct-col h4 { font-size: 13px; margin-bottom: 4px; }
  .ct-col .totals { color: var(--ink-secondary); font-size: 12.5px; margin-bottom: 6px; }
  .ct-col .path { font-size: 12px; color: var(--ink-secondary); margin-bottom: 10px; word-break: break-word; }
  .ct-tree { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
             overflow-x: auto; max-height: 640px; overflow-y: auto; }
  .ct-tree details > summary { list-style: none; cursor: pointer; }
  .ct-tree details > summary::-webkit-details-marker { display: none; }
  .ct-node { display: flex; gap: 10px; white-space: nowrap; padding: 1px 0; align-items: baseline; }
  .ct-node:hover { background: var(--surface-1); }
  .ct-node .tw { width: 12px; color: var(--ink-muted); flex: none; }
  .ct-node .num { flex: none; text-align: right; color: var(--ink-secondary); }
  .ct-node .num b { color: var(--ink-primary); font-weight: 600; }
  .ct-node .nm { overflow: hidden; text-overflow: ellipsis; }
  .ct-node.peak .nm { color: var(--accent); font-weight: 600; }
  .ct-kids { margin-left: 16px; border-left: 1px dotted var(--gridline); padding-left: 4px; }
  .badge { display: inline-block; font-size: 10.5px; font-family: system-ui, sans-serif; font-weight: 600;
           padding: 0 5px; border-radius: 3px; margin-left: 4px; color: #fff; background: #6b6a65; }
  .badge.REC, .badge.INDIRECT, .badge.ALLOCA { background: __COLOR_BAD__; }
  .badge.new { background: #2a78d6; }
  .badge.gone { background: #898781; }
  .ct-dyn { font-size: 12.5px; margin-top: 12px; }
  .ct-dyn ul { margin: 4px 0 4px 18px; }
  .ct-dyn li { margin: 2px 0; word-break: break-word; }
  .why { color: var(--ink-secondary); }
  .ct-blame table td:first-child { text-align: right; width: 50px; }
  .ct-blame td { word-break: break-word; }
</style>
"""

CALL_TREE_JS = r"""
<script>
(function () {
const CT = __CT_DATA__;
const GOOD = "__COLOR_GOOD__", BAD = "__COLOR_BAD__", NEUTRAL = "#3a3f44";
const SIDES = ["baseline", "branch"].filter(s => CT[s]);
const TWO = SIDES.length === 2;
const MAX_DEPTH = 16;
const METRICS = [
  {key: "alloc", label: "Alloc VGPR"}, {key: "vgpr", label: "VGPR"}, {key: "agpr", label: "AGPR"},
  {key: "sgpr", label: "SGPR"}, {key: "scratch", label: "Scratch [B]"}, {key: "dyn", label: "Dyn. stack"},
];

// Internal-linkage kernels end in ".intern.<hash>", and the hash changes with
// the build's paths: match the two sides without it (as resource_usage_diff.py
// does), by the full name only where that is ambiguous. Each side's own name
// (row.m) is what its funcs/dynstack are keyed by.
const INTERN_RE = new RegExp(__INTERN_RE__);
const mkey = m => m.replace(INTERN_RE, "");
const KMAP = new Map();   // match key -> {baseline?: row, branch?: row}
const DYN = {};           // side -> mangled kernel -> dynstack entry
for (const s of SIDES) {
  const n = new Map();
  for (const k of CT[s].kernels) n.set(mkey(k.m), (n.get(mkey(k.m)) || 0) + 1);
  for (const k of CT[s].kernels) {
    const key = n.get(mkey(k.m)) === 1 ? mkey(k.m) : k.m;
    if (!KMAP.has(key)) KMAP.set(key, {});
    KMAP.get(key)[s] = k;
  }
  DYN[s] = new Map(CT[s].dynstack.map(e => [e.kernel, e]));
}
const dname = (s, m) => (CT[s].funcs[m] || {}).d || m;
const kname = e => e.branch ? dname("branch", e.branch.m) : dname("baseline", e.baseline.m);
const peakOf = (s, k) => k.peak_path.length > 1 ? dname(s, k.peak_path[k.peak_path.length - 1]) : "(kernel body)";
const shortName = (n, w) => n.length <= w ? n : n.slice(0, w - 1) + "…";
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

// ---- stats -----------------------------------------------------------------
function statCards() {
  const per = s => {
    const ks = CT[s].kernels;
    return {dyn: CT[s].n_dyn, alloc: Math.max(0, ...ks.map(k => k.alloc)),
            scratch: Math.max(0, ...ks.map(k => k.scratch)), n: ks.length};
  };
  const v = Object.fromEntries(SIDES.map(s => [s, per(s)]));
  const fmt = key => TWO ? `${v.baseline[key]} → ${v.branch[key]}` : `${v.baseline[key]}`;
  const cards = [["Kernels", fmt("n")], ["Kernels with dynamic stack", fmt("dyn")],
                 ["Max Alloc VGPR", fmt("alloc")], ["Max scratch [B/lane]", fmt("scratch")]];
  if (TWO) {
    let up = 0, down = 0;
    for (const e of KMAP.values()) {
      if (!e.baseline || !e.branch) continue;
      const d = e.branch.alloc - e.baseline.alloc;
      if (d > 0) up++; else if (d < 0) down++;
    }
    cards.push(["Alloc VGPR improved / regressed", `${down} / ${up}`]);
  }
  const grid = el("div", "stat-grid");
  for (const [label, value] of cards) {
    const c = el("div", "stat-card");
    c.append(el("div", "stat-value", value), el("div", "stat-label", label));
    grid.append(c);
  }
  document.getElementById("ctStats").append(grid);
}

// ---- kernel table ----------------------------------------------------------
const ROWS = [...KMAP.entries()].map(([key, e]) => ({
  key, name: kname(e), b: e.baseline, n: e.branch,
  status: !TWO ? "single" : e.baseline && e.branch ? "common" : e.branch ? "added" : "removed",
}));
const delta = (r, key) => (r.b && r.n) ? r.n[key] - r.b[key] : 0;
const COLS = [{key: "name", label: "Kernel"}, ...METRICS, {key: "peak", label: "VGPR peak set by"}];
let sort = {key: "alloc", desc: true};
let selected = null;

function sortValue(r, key) {
  if (key === "name") return r.name;
  if (key === "peak") return r.n ? peakOf("branch", r.n) : peakOf("baseline", r.b);
  if (TWO) return Math.abs(delta(r, key));   // size of change, like the table above
  return r.b[key];
}

function buildHeader() {
  const tr = document.querySelector("#ctTable thead tr");
  COLS.forEach(c => {
    const th = el("th", "", c.label);
    th.title = TWO && METRICS.includes(c) ? "Sort by size of change (sign ignored)" : "Click to sort";
    th.addEventListener("click", () => {
      if (sort.key === c.key) sort.desc = !sort.desc;
      else sort = {key: c.key, desc: c.key !== "name" && c.key !== "peak"};
      renderTable();
    });
    tr.append(th);
  });
}

function renderTable() {
  const filter = document.getElementById("ctSearchBox").value.toLowerCase();
  const changedOnly = document.getElementById("ctChangedOnly").checked;
  const rows = ROWS.filter(r => r.name.toLowerCase().includes(filter) &&
    (!changedOnly || r.status !== "common" || METRICS.some(mt => delta(r, mt.key) !== 0)));
  rows.sort((a, b) => {
    const av = sortValue(a, sort.key), bv = sortValue(b, sort.key);
    if (av < bv) return sort.desc ? 1 : -1;
    if (av > bv) return sort.desc ? -1 : 1;
    return a.name < b.name ? -1 : 1;
  });
  document.getElementById("ctSummary").textContent = `${rows.length} of ${ROWS.length} kernels`;
  const tbody = document.querySelector("#ctTable tbody");
  tbody.textContent = "";
  for (const r of rows) {
    const tr = el("tr");
    if (r.key === selected) tr.classList.add("selected");
    const nm = el("td", "", r.name + (r.status === "added" ? "  [added]" : r.status === "removed" ? "  [removed]" : ""));
    tr.append(nm);
    for (const mt of METRICS) {
      const td = el("td");
      const fmt = v => mt.key === "dyn" ? (v ? "yes" : "no") : String(v);
      if (r.b && r.n) {
        const d = delta(r, mt.key);
        td.textContent = mt.key === "dyn" ? (d ? `${fmt(r.b.dyn)} → ${fmt(r.n.dyn)}` : fmt(r.n.dyn))
                                         : `${r.n[mt.key]} (${d > 0 ? "+" : ""}${d})`;
        td.title = `${fmt(r.b[mt.key])} → ${fmt(r.n[mt.key])}`;
        if (TWO) {
          td.style.backgroundColor = d === 0 ? NEUTRAL : d > 0 ? BAD : GOOD;
          td.style.color = "#fff"; td.style.fontWeight = "600";
        }
      } else {
        td.textContent = fmt((r.n || r.b)[mt.key]);
      }
      tr.append(td);
    }
    const pa = r.b && peakOf("baseline", r.b), pn = r.n && peakOf("branch", r.n);
    const peak = TWO && pa && pn && pa !== pn ? `${pa}  →  ${pn}` : (pn || pa);
    const ptd = el("td", "peak", peak); ptd.title = peak;
    tr.append(ptd);
    tr.addEventListener("click", () => { selected = r.key; renderTable(); renderDetail(); });
    tbody.append(tr);
  }
  document.querySelectorAll("#ctTable thead th").forEach((th, i) => {
    const on = COLS[i].key === sort.key;
    th.classList.toggle("sorted", on);
    th.classList.toggle("asc", on && !sort.desc);
  });
}

// ---- call tree ---------------------------------------------------------------
// Functions reachable from root, without any .intern.<hash> suffix.
function reachable(s, root) {
  const seen = new Set(), stack = [root];
  while (stack.length) {
    const f = stack.pop();
    if (seen.has(f)) continue;
    seen.add(f);
    for (const c of (CT[s].funcs[f] || {c: []}).c) stack.push(c);
  }
  return new Set([...seen].map(mkey));
}

function nodeRow(s, fn, ctx, cyc, hasKids) {
  const f = CT[s].funcs[fn] || {d: fn, own: [0, 0, 0, 0], tot: [0, 0, 0, 0], fl: [], tfl: [], c: []};
  const row = el("div", "ct-node" + (ctx.peak.has(fn) ? " peak" : ""));
  row.append(el("span", "tw", hasKids ? "▸" : ""));
  const num = (own, tot, w, unit, tip) => {
    const sp = el("span", "num");
    sp.style.width = w;
    sp.title = tip;
    sp.append(el("b", "", String(own)), document.createTextNode(`/${tot}${unit}`));
    return sp;
  };
  row.append(num(f.own[0], f.tot[0], "8.5ch", "v", "VGPR own/total"));
  row.append(el("span", "num", f.own[1] ? `+${f.own[1]}a` : ""));
  row.lastChild.style.width = "5ch";
  row.append(num(f.own[2], f.tot[2], "8.5ch", "s", "SGPR own/total"));
  row.append(num(f.own[3], f.tot[3], "10ch", "B", "scratch own/total [bytes/lane]"));
  const nm = el("span", "nm", f.d);
  nm.title = f.d + "\n" + fn;
  for (const fl of f.fl) nm.append(el("span", "badge " + fl, fl));
  if (ctx.other && !ctx.other.has(mkey(fn))) {
    const b = el("span", "badge " + (s === "branch" ? "new" : "gone"), s === "branch" ? "new" : "gone");
    b.title = s === "branch" ? "not called (non-inlined) from this kernel in the baseline"
                             : "no longer called (non-inlined) from this kernel in the branch";
    nm.append(b);
  }
  if (cyc) nm.append(el("span", "badge", "cycle"));
  row.append(nm);
  return row;
}

function kidsOf(s, fn, ctx) {
  const fs = CT[s].funcs;
  return (fs[fn] ? fs[fn].c : [])
    .filter(c => { const f = fs[c]; return !f || f.tot[0] >= ctx.minV || f.tfl.some(x => x !== "EXTERNAL"); })
    .sort((a, b) => ((fs[b] || {tot: [0]}).tot[0] - (fs[a] || {tot: [0]}).tot[0]) || (a < b ? -1 : 1));
}

function treeNode(s, fn, depth, stack, ctx) {
  const cyc = stack.has(fn);
  const kids = cyc || depth >= MAX_DEPTH ? [] : kidsOf(s, fn, ctx);
  if (!kids.length) return nodeRow(s, fn, ctx, cyc, false);
  const det = el("details");
  const sum = el("summary");
  sum.append(nodeRow(s, fn, ctx, cyc, true));
  det.append(sum);
  const tw = sum.querySelector(".tw");
  let built = false;
  // Children are built on first expand: the call graph is a DAG, and
  // expanding all of it into a tree up front can be large.
  const build = () => {
    if (built) return;
    built = true;
    const box = el("div", "ct-kids");
    const st = new Set(stack); st.add(fn);
    for (const c of kids) box.append(treeNode(s, c, depth + 1, st, ctx));
    det.append(box);
  };
  det.addEventListener("toggle", () => {
    if (det.open) build();
    tw.textContent = det.open ? "▾" : "▸";
  });
  if (depth === 0 || ctx.peak.has(fn) || ctx.expandAll) {
    build();
    det.open = true;
    tw.textContent = "▾";
  }
  return det;
}

const view = {minV: 0, expandAll: false};

function dynPanel(s, m) {
  const box = el("div", "ct-dyn");
  const e = DYN[s].get(m);
  if (!e) { box.append(el("div", "why", "No dynamic stack.")); return box; }
  const fl = e.flags;
  box.append(el("strong", "", "Dynamic stack: "),
             document.createTextNode(`recursion=${fl.has_recursion} indirect=${fl.has_indirect_call} alloca=${fl.has_dyn_sized_stack}`));
  const ul = el("ul");
  for (const src of e.sources) {
    const li = el("li");
    li.append(el("span", "", dname(s, src.fn)), el("span", "why", `  own ${src.own.join(", ")}`));
    if (src.in_ir === false) li.append(el("div", "why", "(not found in IR)"));
    if (src.indirect) li.append(el("div", "why", `${src.indirect} indirect call(s)`));
    if (src.calls.length) {
      const cu = el("ul");
      for (const c of src.calls) {
        const cl = el("li");
        cl.append(document.createTextNode("calls " + dname(s, c.callee) + ", not norecurse:"));
        const ru = el("ul");
        for (const r of c.reasons) ru.append(el("li", "why", r));
        cl.append(ru);
        cu.append(cl);
      }
      li.append(cu);
    }
    ul.append(li);
  }
  box.append(ul);
  if (!CT[s].has_ir)
    box.append(el("div", "why", "Why each callee is not norecurse needs the module's IR: this JSON was " +
      "written without `resource_call_tree.py json --ir <module IR>`."));
  return box;
}

function renderDetail() {
  const root = document.getElementById("ctDetail");
  root.textContent = "";
  if (!selected) return;
  const e = KMAP.get(selected);
  const head = el("div", "ct-detail-head");
  head.append(el("h3", "", kname(e)));
  const exp = el("button", "", "Expand all");
  exp.addEventListener("click", () => { view.expandAll = true; renderDetail(); view.expandAll = false; });
  const col = el("button", "", "Collapse to peak path");
  col.addEventListener("click", () => renderDetail());
  const lbl = el("label", "", "hide subtrees below VGPR ");
  const minIn = el("input"); minIn.type = "number"; minIn.min = 0; minIn.value = view.minV;
  minIn.title = "subtrees carrying REC/INDIRECT/ALLOCA stay visible";
  minIn.addEventListener("change", () => { view.minV = parseInt(minIn.value, 10) || 0; renderDetail(); });
  lbl.append(minIn);
  head.append(exp, col, lbl);
  root.append(head);
  const cols = el("div", "ct-cols");
  for (const s of SIDES) {
    const k = e[s];
    const c = el("div", "ct-col");
    c.append(el("h4", "", `${s === "baseline" ? "Baseline" : "Branch"} (${CT.labels[s]})`));
    if (!k) { c.append(el("div", "why", "kernel not present")); cols.append(c); continue; }
    c.append(el("div", "totals",
      `Alloc ${k.alloc} (VGPR ${k.vgpr}, AGPR ${k.agpr})  ·  SGPR ${k.sgpr}  ·  ` +
      `scratch ${k.scratch} B/lane  ·  dynamic stack ${k.dyn ? "yes" : "no"}`));
    if (k.peak_path.length > 1)
      c.append(el("div", "path", "VGPR peak path: " + k.peak_path.map(f => shortName(dname(s, f), 60)).join("  →  ")));
    const other = TWO ? SIDES.find(x => x !== s) : null;
    const ctx = {peak: new Set(k.peak_path), minV: view.minV, expandAll: view.expandAll,
                 other: other && e[other] ? reachable(other, e[other].m) : null};
    const tree = el("div", "ct-tree");
    tree.append(treeNode(s, k.m, 0, new Set(), ctx));
    c.append(tree, dynPanel(s, k.m));
    cols.append(c);
  }
  root.append(cols);
  const legend = el("p", "legend");
  legend.style.marginTop = "8px";
  legend.textContent = "Each row: own/total VGPR, own AGPR, own/total SGPR, own/total scratch, function. " +
    "Total = max over callees (scratch: own frame + deepest callee). Highlighted = the call chain that " +
    "sets the kernel's VGPR peak. Only functions that survive as real calls appear; inlined code is " +
    "folded into its caller. REC = has_recursion (forces a dynamic stack), INDIRECT = indirect call, " +
    "ALLOCA = dynamically sized stack object, EXTERNAL = no definition in the module; new/gone = " +
    "called from this kernel on only one side.";
  root.append(legend);
}

// ---- blame -------------------------------------------------------------------
function renderBlame() {
  const root = document.getElementById("ctBlame");
  for (const s of SIDES) {
    const c = el("div", "ct-col ct-blame");
    c.append(el("h4", "", `${s === "baseline" ? "Baseline" : "Branch"} (${CT.labels[s]}): ` +
                          `${CT[s].n_dyn} of ${CT[s].kernels.length} kernels use a dynamic stack`));
    if (!CT[s].blame.length) {
      c.append(el("div", "why", CT[s].has_ir || !CT[s].n_dyn ? "none" :
        "needs the module's IR (resource_call_tree.py json --ir)"));
    } else {
      const t = el("table");
      const hr = el("tr");
      ["edges", "callee", "reason"].forEach(h => hr.append(el("th", "", h)));
      t.append(hr);
      for (const [callee, reason, n] of CT[s].blame.slice(0, 25)) {
        const tr = el("tr");
        tr.append(el("td", "", String(n)), el("td", "", dname(s, callee)), el("td", "", reason));
        t.append(tr);
      }
      c.append(t);
    }
    root.append(c);
  }
}

statCards();
buildHeader();
document.getElementById("ctSearchBox").addEventListener("input", renderTable);
document.getElementById("ctChangedOnly").addEventListener("change", renderTable);
if (!TWO) document.getElementById("ctChangedOnly").parentElement.style.display = "none";
renderTable();
renderBlame();
})();
</script>
"""


def load_call_tree(path):
    if not path:
        return None
    if not path.exists():
        sys.exit(f"error: call-tree json not found: {path}")
    with open(path) as f:
        return json.load(f)


def render_call_tree(args):
    """-> (section_html, script_html); both empty when no call tree was given."""
    base, branch = load_call_tree(args.call_tree_baseline), load_call_tree(
        args.call_tree_branch
    )
    if base is None and branch is None:
        return "", ""
    data = {
        "labels": {
            "baseline": rud.short_commit(args.baseline_commit, 12) or "baseline",
            "branch": rud.short_commit(args.branch_commit, 12) or "branch",
        }
    }
    # Only the side(s) present; a one-sided comparison renders as a snapshot.
    if base is not None:
        data["baseline"] = base
    if branch is not None:
        data["branch" if base is not None else "baseline"] = branch
        if base is None:
            data["labels"]["baseline"] = data["labels"]["branch"]
    payload = script_json(data)
    js = (
        CALL_TREE_JS.replace("__COLOR_GOOD__", rud.COLOR_GOOD)
        .replace("__COLOR_BAD__", rud.COLOR_BAD)
        .replace("__INTERN_RE__", script_json(rud.INTERN_SUFFIX_RE.pattern))
    )
    script = CALL_TREE_CSS.replace("__COLOR_BAD__", rud.COLOR_BAD) + js.replace(
        "__CT_DATA__", payload
    )
    legend = _read_html(args.call_tree_legend_html) or DEFAULT_CALL_TREE_LEGEND
    return CALL_TREE_SECTION_HTML.replace("__CT_LEGEND__", legend), script


DEFAULT_CALL_TREE_LEGEND = (
    "Kernels from the assembly resource_call_tree.py was given, with the "
    "resources of every non-inlined function they reach."
)


def _read_html(path):
    """Contents of a project-provided HTML fragment, or "" when not given."""
    if path is None:
        return ""
    if not path.exists():
        sys.exit(f"error: HTML fragment not found: {path}")
    return path.read_text().strip()


def render_page(args, baseline_rows, branch_rows, diff_rows):
    metrics = [{"key": c, "label": RESOURCE_LABELS[c]} for c in REPORT_COLS] + [
        {"key": OCC_COL, "label": OCC_LABEL}
    ]

    def kernels_json(rows):
        return [
            {
                "demangled_name": r.get("demangled_name", ""),
                "DynamicStack": r.get("DynamicStack", ""),
                **{c: r.get(c, "") for c in NUMERIC_COLS},
            }
            for r in rows
        ]

    kernels_by_commit = {"baseline": kernels_json(baseline_rows)}
    stats_html_by_commit = {"baseline": render_stat_cards(compute_stats(baseline_rows))}
    if branch_rows is not None:
        kernels_by_commit["branch"] = kernels_json(branch_rows)
        stats_html_by_commit["branch"] = render_stat_cards(compute_stats(branch_rows))

    baseline_short = (
        rud.short_commit(args.baseline_commit, 12)
        if args.baseline_commit
        else "(working tree)"
    )
    prefix = f"{args.project} resource usage" if args.project else "Resource usage"
    if args.branch_commit:
        title = (
            f"{prefix} — {baseline_short} vs {rud.short_commit(args.branch_commit, 12)}"
        )
    else:
        title = f"{prefix} — {baseline_short}"

    call_tree_section, call_tree_script = render_call_tree(args)
    return PAGE_TEMPLATE.format(
        title=html.escape(title),
        arch=html.escape(baseline_rows[0]["arch"]) if baseline_rows else "?",
        build_config=(
            html.escape(baseline_rows[0]["build_config"]) if baseline_rows else "?"
        ),
        comparison_section=render_comparison_section(
            diff_rows, args.baseline_commit, args.branch_commit
        ),
        commit_toggle=render_commit_toggle(args.baseline_commit, args.branch_commit),
        notes=NOTES_HTML.replace("__PROJECT_NOTES__", _read_html(args.notes_html)),
        call_tree_section=call_tree_section,
        call_tree_script=call_tree_script,
        kernels_by_commit_json=script_json(kernels_by_commit),
        stats_html_by_commit_json=script_json(stats_html_by_commit),
        metrics_json=script_json(metrics),
        top_n=args.top,
        occ_col=OCC_COL,
        color_good=rud.COLOR_GOOD,
        color_bad=rud.COLOR_BAD,
        color_neutral=rud.COLOR_NEUTRAL,
        diff_rows_json=script_json(diff_rows),
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--baseline-csv", required=True, type=Path, help="this commit's res-<sha>.csv"
    )
    ap.add_argument("--baseline-commit", default="", help="this commit's sha/ref")
    ap.add_argument(
        "--branch-csv",
        type=Path,
        default=None,
        help="the other commit's res-<sha>.csv (omit for a single-commit snapshot)",
    )
    ap.add_argument("--branch-commit", default="", help="the other commit's sha/ref")
    ap.add_argument(
        "--diff-csv",
        type=Path,
        default=None,
        help="an already-generated res_diff_<Column>.csv (see resource_usage_diff.py); "
        "any one metric's file carries the full multi-metric diff data. Only "
        "meaningful together with --branch-csv.",
    )
    ap.add_argument(
        "--call-tree-baseline",
        type=Path,
        default=None,
        help="baseline's call_tree.json (resource_call_tree.py json); adds the "
        "'Call tree' section",
    )
    ap.add_argument(
        "--call-tree-branch",
        type=Path,
        default=None,
        help="branch's call_tree.json; with --call-tree-baseline, the section "
        "compares the two",
    )
    ap.add_argument("--project", default="", help="project name for the page title")
    ap.add_argument(
        "--notes-html",
        type=Path,
        default=None,
        help="HTML fragment appended to the 'Reading this report' notes, e.g. "
        "what the kinds of rows in a project's CSVs mean",
    )
    ap.add_argument(
        "--call-tree-legend-html",
        type=Path,
        default=None,
        help="HTML fragment describing which kernels the 'Call tree' section shows",
    )
    ap.add_argument("--out", required=True, type=Path, help="output HTML path")
    ap.add_argument(
        "--top",
        type=int,
        default=20,
        help="unused (kept for compatibility with existing callers) -- the per-commit "
        "chart this used to size was removed since the sortable/scrollable 'All "
        "kernels' table already covers top-by-any-metric",
    )
    args = ap.parse_args()

    if not args.baseline_csv.exists():
        sys.exit(f"error: baseline csv not found: {args.baseline_csv}")
    baseline_rows = load_kernels(args.baseline_csv)
    if not baseline_rows:
        sys.exit(f"error: no kernel rows in {args.baseline_csv}")

    branch_rows = None
    if args.branch_csv:
        if not args.branch_csv.exists():
            sys.exit(f"error: branch csv not found: {args.branch_csv}")
        branch_rows = load_kernels(args.branch_csv)
        if not branch_rows:
            sys.exit(f"error: no kernel rows in {args.branch_csv}")

    diff_rows = []
    if args.diff_csv:
        if branch_rows is None:
            sys.exit("error: --diff-csv requires --branch-csv/--branch-commit")
        if not args.diff_csv.exists():
            sys.exit(f"error: diff csv not found: {args.diff_csv}")
        diff_rows = load_diff_rows(args.diff_csv)

    html_out = render_page(args, baseline_rows, branch_rows, diff_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html_out)
    print(f"Wrote dashboard to {args.out}")


if __name__ == "__main__":
    main()
