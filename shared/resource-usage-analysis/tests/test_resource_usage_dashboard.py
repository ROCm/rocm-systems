###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""resource_usage_dashboard.py: CSVs (+ diff, call trees) -> one HTML page."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import resource_usage_dashboard as dash
from conftest import FIXTURES, run_tool, write_csv
from test_resource_usage_diff import kernel

EVIL = 'x</script><script>alert("pwned")</script><!--'


def embedded_json(page: str, var: str) -> Any:
    """The value of `const <var> = ...;` in the page's script."""
    m = re.search(rf"const {var} = (.*?);\n", page)
    assert m, var
    return json.loads(m.group(1))


def test_script_json_cannot_close_the_script_element() -> None:
    text = dash.script_json({"name": EVIL})
    assert "<" not in text
    assert json.loads(text) == {"name": EVIL}


def test_compute_stats_skips_unknown_values() -> None:
    rows = [
        kernel("a", VGPRs="10", SGPRsSpill="2", DynamicStack="True"),
        kernel("b", VGPRs=""),
        kernel("c", VGPRs="30"),
    ]
    stats = dash.compute_stats(rows)
    assert stats["kernel_count"] == 3
    assert stats["VGPRs"] == {"max": 30, "avg": 20.0}
    assert stats["spill_count"] == 1
    assert stats["dynamic_stack_count"] == 1


def test_a_kernel_built_several_times_counts_once() -> None:
    rows = [
        kernel("lib", VGPRs="16", origin="Linking app_a", SGPRsSpill="1"),
        kernel("lib", VGPRs="16", origin="Linking app_b", SGPRsSpill="1"),
        kernel("lib", VGPRs="40", origin="Building tester.o"),
        kernel("other", VGPRs="10"),
    ]
    stats = dash.compute_stats(rows)
    assert stats["kernel_count"] == 2
    # Over each kernel's distinct results: 16, 40 and 10.
    assert stats["VGPRs"] == {"max": 40, "avg": 22.0}
    assert stats["spill_count"] == 1


def test_collapse_occurrences_keeps_build_steps_and_marks_unresolved() -> None:
    rows = [
        kernel("lib", VGPRs="16", origin="Linking app_a"),
        kernel("lib", VGPRs="16", origin="Linking app_b"),
        kernel("ind", VGPRs="", unresolved="VGPRs"),
    ]
    lib, ind = dash.collapse_occurrences(rows)
    assert (lib["n"], lib["origins"], lib["VGPRs"]) == (
        2,
        ["Linking app_a", "Linking app_b"],
        "16",
    )
    assert (ind["n"], ind["origins"], ind["VGPRs"], ind["AGPRs"]) == (1, [], "?", "0")


def test_collapse_occurrences_unknown_is_only_what_unresolved_lists() -> None:
    # "?" for every column the row lists as unresolved, the dynamic stack
    # included (a collector can mark it unknown); a value the build did not
    # report stays blank.
    (fallback,) = dash.collapse_occurrences(
        [
            kernel(
                "fallback",
                AGPRs="",
                OccupancyWavesPerSIMD="",
                DynamicStack="",
                unresolved="OccupancyWavesPerSIMD DynamicStack",
            )
        ]
    )
    assert (fallback["OccupancyWavesPerSIMD"], fallback["DynamicStack"]) == ("?", "?")
    assert (fallback["AGPRs"], fallback["VGPRs"]) == ("", "0")


def page_scripts(page: str) -> int:
    return page.count("</script>")


def inline_scripts(page: str) -> list[str]:
    """The source of every <script> element of a page."""
    return re.findall(r"<script\b[^>]*>(.*?)</script>", page, re.S)


def diff_csv(tmp_path: Path, a: Path, b: Path) -> Path:
    """resource_usage_diff.py's res_diff_VGPRs.csv of a -> b, in tmp_path."""
    p = run_tool(
        "resource_usage_diff.py",
        *("--baseline", a, "--branch", b, "--out-dir", tmp_path),
        *("--sort-by", "VGPRs", "--no-chart"),
    )
    assert p.returncode == 0, p.stderr
    return tmp_path / "res_diff_VGPRs.csv"


def call_tree_json(tmp_path: Path, name: str, *args: str | Path) -> Path:
    """resource_call_tree.py json of a fixture, as tmp_path/<name>."""
    out = tmp_path / name
    p = run_tool("resource_call_tree.py", "json", *args, "-o", out)
    assert p.returncode == 0, p.stderr
    return out


@pytest.fixture(scope="module")
def pages(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[str, int]]:
    """{kind: (page, number of <script> elements it should have)} for a
    comparison with call trees on both sides, one with only the branch's call
    tree, and a snapshot. The CSVs hold the kinds of value the tables tell
    apart: unresolved, not reported, changed, added and removed."""
    tmp_path = tmp_path_factory.mktemp("pages")
    a = write_csv(
        tmp_path / "a.csv",
        [
            kernel("ind", VGPRs="", unresolved="VGPRs"),
            kernel("noagpr", AGPRs=""),
            kernel("lib", VGPRs="16", origin="Linking app_a"),
            kernel("lib", VGPRs="16", origin="Linking app_b"),
            kernel("gone", VGPRs="8"),
        ],
    )
    b = write_csv(
        tmp_path / "b.csv",
        [
            kernel("ind", VGPRs="", unresolved="VGPRs"),
            kernel("noagpr", AGPRs="4"),
            kernel("lib", VGPRs="24", origin="Linking app_a"),
            kernel("new", VGPRs="8", DynamicStack="True"),
        ],
    )
    d = diff_csv(tmp_path, a, b)
    ct_a = call_tree_json(tmp_path, "a.json", FIXTURES / "sample-gfx950.s")
    ct_b = call_tree_json(
        tmp_path,
        "b.json",
        *(FIXTURES / "calls-gfx950.s", "--ir", FIXTURES / "calls-gfx950.ll"),
    )
    both = ("--baseline-csv", a, "--baseline-commit", "aaaa", "--branch-csv", b)
    trees = ("--call-tree-baseline", ct_a, "--call-tree-branch", ct_b)
    runs: dict[str, tuple[list[str | Path], int]] = {
        "comparison": ([*both, "--diff-csv", d, *trees], 2),
        "one-sided call tree": ([*both, "--call-tree-branch", ct_b], 2),
        "snapshot": (["--baseline-csv", a], 1),
    }
    built = {}
    for kind, (args, n_scripts) in runs.items():
        out = tmp_path / f"{kind}.html"
        p = run_tool("resource_usage_dashboard.py", *args, "--out", out)
        assert p.returncode == 0, (kind, p.stderr)
        built[kind] = (out.read_text(encoding="utf-8"), n_scripts)
    return built


def test_dashboard_scripts_compile(pages: dict[str, tuple[str, int]]) -> None:
    # The page is only as good as its JavaScript: a syntax error (e.g. a
    # brace lost in the str.format template) leaves every table empty.
    # new Function() compiles a script without running it.
    quickjs = pytest.importorskip("quickjs")
    ctx = quickjs.Context()
    for kind, (page, n_scripts) in pages.items():
        scripts = inline_scripts(page)
        assert len(scripts) == n_scripts, kind
        for i, src in enumerate(scripts):
            try:
                ctx.eval(f"new Function({json.dumps(src)})")
            except quickjs.JSException as e:
                pytest.fail(f"{kind} dashboard, script {i + 1}: {e}")


def page_text(page: str) -> str:
    """The page with its JS string concatenations joined and its whitespace
    collapsed, so a sentence can be found however it is wrapped."""
    return " ".join(re.sub(r'["`]\s*\+\s*["`]', "", page).split())


def test_page_says_what_unknown_and_blank_mean(
    pages: dict[str, tuple[str, int]],
) -> None:
    # Per commit, "?" is a value the CSV lists as unresolved and a blank cell
    # one the build did not report; a change is unknown when a side's value is
    # unknown or only one side has one (resource_usage_diff.py's _delta).
    text = page_text(pages["comparison"][0])
    assert (
        "<strong>?</strong> marks a value that is unknown: the CSV's "
        "<code>unresolved</code> column lists it" in text
    )
    assert "A blank cell means the build reported no value for that column" in text
    assert (
        "The comparison counts a change, of a metric or of the dynamic stack, as "
        "unknown when either side's value is unknown or only one side has a value; "
        "with no value on either side, and unknown on neither, it is unchanged." in text
    )
    m = re.search(r'if \(k\[col\] === "\?"\) td\.title = "([^"]*)"', text)
    assert m and "unresolved" in m.group(1) and "no value" not in m.group(1)
    assert (
        "<strong>?</strong> marks a change that is unknown, of a metric or of the "
        "dynamic stack: a side's value is unknown (<strong>?</strong> in the All "
        "kernels table below), or only one side has a value" in text
    )
    assert "since a side's value is unknown or only one side has a value" in text


def test_call_tree_legend_says_what_sets_alloca(
    pages: dict[str, tuple[str, int]],
) -> None:
    # LLVM sets has_dyn_sized_stack for an indirect call or a call to a
    # declaration too, so a function without an alloca can carry ALLOCA, and
    # the dynamic-stack panel shows the flag by its name, not as "alloca=".
    text = page_text(pages["comparison"][0])
    assert (
        "ALLOCA = has_dyn_sized_stack: a dynamically sized stack object, or "
        "(LLVM sets it for these too) an indirect call or a call to a function "
        "only declared in the module" in text
    )
    assert "alloca=" not in text


# Just enough DOM for the page's main script: an element per id or selector,
# made on first use. "#<table> thead th" are the cells of "#<table> thead tr";
# the commit toggle's buttons are not needed.
DOM_SHIM = r"""
class El {
  constructor() {
    this.children = []; this.text = ""; this.title = ""; this.value = "";
    this.style = {}; this.dataset = {}; this.listeners = {};
    this.classList = { toggle() {} };
  }
  get textContent() { return this.text + this.children.map(c => c.textContent).join(""); }
  set textContent(v) { this.text = String(v); this.children = []; }
  appendChild(c) { this.children.push(c); return c; }
  addEventListener(type, f) { (this.listeners[type] = this.listeners[type] || []).push(f); }
  click() { (this.listeners.click || []).forEach(f => f()); }
}
const NODES = {};
const node = sel => NODES[sel] || (NODES[sel] = new El());
var document = {
  createElement: () => new El(),
  getElementById: id => node("#" + id),
  querySelector: node,
  querySelectorAll: sel => sel.endsWith(" thead th") ? node(sel.slice(0, -2) + "tr").children : [],
};
"""


def comparison_table(ctx: Any) -> list[list[list[str]]]:
    """The comparison table's rows: per cell, its text, title and color."""
    rows: list[list[list[str]]] = json.loads(
        ctx.eval(
            'JSON.stringify(document.querySelector("#diffTable tbody").children'
            ".map(tr => tr.children.map(td => "
            '[td.textContent, td.title, td.style.backgroundColor || ""])))'
        )
    )
    return rows


def test_comparison_shows_an_unknown_dynamic_stack_change(tmp_path: Path) -> None:
    quickjs = pytest.importorskip("quickjs")
    unresolved = {"DynamicStack": "", "unresolved": "DynamicStack"}
    a = write_csv(
        tmp_path / "a.csv",
        [kernel(k) for k in ("flip", "fallback", "one_side", "same", "gone")],
    )
    b = write_csv(
        tmp_path / "b.csv",
        [
            kernel("flip", DynamicStack="True"),
            kernel("fallback", **unresolved),
            kernel("one_side", DynamicStack=""),
            kernel("same"),
        ],
    )
    out = tmp_path / "d.html"
    p = run_tool(
        "resource_usage_dashboard.py",
        *("--baseline-csv", a, "--branch-csv", b),
        *("--diff-csv", diff_csv(tmp_path, a, b), "--out", out),
    )
    assert p.returncode == 0, p.stderr
    ctx = quickjs.Context()
    ctx.eval(DOM_SHIM)
    ctx.eval(inline_scripts(out.read_text(encoding="utf-8"))[0])

    red, gray, unknown = (
        ctx.eval(c) for c in ("COLOR_BAD", "COLOR_NEUTRAL", "COLOR_UNKNOWN")
    )
    why = (
        "the change is unknown, since a side's value is unknown or only one "
        "side has a value"
    )
    stack = {row[0][0]: row[-1] for row in comparison_table(ctx)}
    assert stack == {
        "flip": ["False → True", "gained a dynamic stack", red],
        "fallback": ["- (?)", f"False → -: {why}", unknown],
        "one_side": ["- (?)", f"False → -: {why}", unknown],
        "same": ["False", "False → False", gray],
        "gone": ["False", "False → -", gray],
    }
    assert ctx.eval('document.getElementById("diffSummary").textContent') == (
        "VGPRs: 0 changed. Dynamic stack: 1 changed, 2 unknown. 0 added, "
        "1 removed. Showing 5 kernels."
    )
    # Sorted by the column: flips, unknown changes, added/removed, the rest.
    ctx.eval(
        'const th = document.querySelectorAll("#diffTable thead th"); '
        "th[th.length - 1].click()"
    )
    assert [row[0][0] for row in comparison_table(ctx)] == [
        "flip",
        "fallback",
        "one_side",
        "gone",
        "same",
    ]


def test_snapshot_page(tmp_path: Path) -> None:
    csv = write_csv(tmp_path / "a.csv", [kernel("k", VGPRs="12")])
    out = tmp_path / "sub" / "dash.html"
    p = run_tool(
        "resource_usage_dashboard.py",
        *("--baseline-csv", csv, "--baseline-commit", "abcdef0123456789"),
        *("--project", "proj", "--out", out),
    )
    assert p.returncode == 0, p.stderr
    page = out.read_text(encoding="utf-8")
    assert "<title>proj resource usage — abcdef012345</title>" in page
    assert 'id="diffTable"' not in page  # no comparison section
    assert 'class="commit-toggle"' not in page


def test_comparison_page_with_hostile_names(tmp_path: Path) -> None:
    a = write_csv(tmp_path / "a.csv", [kernel(EVIL, VGPRs="10")])
    b = write_csv(tmp_path / "b.csv", [kernel(EVIL, VGPRs="20")])
    d = diff_csv(tmp_path, a, b)
    ct = tmp_path / "ct.json"
    p = run_tool(
        "resource_call_tree.py", "json", FIXTURES / "sample-gfx950.s", "-o", ct
    )
    assert p.returncode == 0, p.stderr

    plain = tmp_path / "plain.html"
    p = run_tool(
        "resource_usage_dashboard.py",
        *("--baseline-csv", a, "--baseline-commit", "aaaa"),
        *("--branch-csv", b, "--branch-commit", "bbbb", "--out", plain),
    )
    assert p.returncode == 0, p.stderr

    out = tmp_path / "dash.html"
    p = run_tool(
        "resource_usage_dashboard.py",
        *("--baseline-csv", a, "--baseline-commit", "aaaa"),
        *("--branch-csv", b, "--branch-commit", "bbbb", "--diff-csv", d),
        *("--call-tree-baseline", ct, "--call-tree-branch", ct, "--out", out),
    )
    assert p.returncode == 0, p.stderr
    page = out.read_text(encoding="utf-8")
    assert 'id="diffTable"' in page and 'class="commit-toggle"' in page
    assert "Call tree" in page
    # The kernel name never ends a <script> early: the page has as many
    # </script> as one built from harmless data, plus the call tree's.
    assert EVIL not in page
    assert page_scripts(page) == page_scripts(plain.read_text(encoding="utf-8")) + 1
    (row,) = embedded_json(page, "DIFF_ROWS")
    assert row["demangled_name"] == EVIL
    assert row["VGPRs_delta"] == "10"


def test_one_sided_call_tree_stays_on_its_side(tmp_path: Path) -> None:
    # A comparison where only the branch recorded a call tree.
    csv = write_csv(tmp_path / "a.csv", [kernel("k")])
    ct = tmp_path / "ct.json"
    p = run_tool(
        "resource_call_tree.py", "json", FIXTURES / "sample-gfx908.s", "-o", ct
    )
    assert p.returncode == 0, p.stderr
    out = tmp_path / "d.html"
    p = run_tool(
        "resource_usage_dashboard.py",
        *("--baseline-csv", csv, "--baseline-commit", "aaaa"),
        *("--branch-csv", csv, "--branch-commit", "bbbb"),
        *("--call-tree-branch", ct, "--out", out),
    )
    assert p.returncode == 0, p.stderr
    data = embedded_json(out.read_text(encoding="utf-8"), "CT")
    assert "baseline" not in data and data["branch"]["version"] == 1
    assert data["labels"] == {"baseline": "aaaa", "branch": "bbbb"}


def test_input_errors(tmp_path: Path) -> None:
    csv = write_csv(tmp_path / "a.csv", [kernel("k")])
    empty = write_csv(tmp_path / "empty.csv", [])
    not_tree = tmp_path / "list.json"
    not_tree.write_text("[]")
    out = tmp_path / "d.html"
    cases: list[tuple[list[str | Path], str]] = [
        (["--baseline-csv", tmp_path / "nope.csv"], "baseline csv not found"),
        (["--baseline-csv", empty], "no kernel rows"),
        (["--baseline-csv", csv, "--diff-csv", csv], "--diff-csv needs --branch-csv"),
        (
            ["--baseline-csv", csv, "--call-tree-branch", csv],
            "--call-tree-branch needs --branch-csv",
        ),
        (["--baseline-csv", csv, "--call-tree-baseline", not_tree], "is not"),
    ]
    for args, msg in cases:
        p = run_tool("resource_usage_dashboard.py", *args, "--out", out)
        assert p.returncode != 0 and msg in p.stderr, (args, p.stderr)
