###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""resource_usage_diff.py: two resource-usage CSVs -> per-kernel deltas."""

from __future__ import annotations

import itertools
import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

import resource_usage_diff as rud
from conftest import read_csv, run_tool, write_csv


def kernel(name: str, **cols: str) -> dict[str, str]:
    """A CSV row for kernel `name`; every metric 0 unless given."""
    row = {
        "arch": "gfx950",
        "build_config": "default",
        "commit": "c",
        "source_file": "src/k.hip",
        "line": "1",
        "mangled_name": name,
        "demangled_name": name,
        "DynamicStack": "False",
    }
    row.update({c: "0" for c in rud.NUMERIC_COLS})
    row.update(cols)
    return row


def diff(
    tmp_path: Path, base: list[dict[str, str]], branch: list[dict[str, str]]
) -> list[rud.DiffRow]:
    a = rud.load(write_csv(tmp_path / "a.csv", base))
    b = rud.load(write_csv(tmp_path / "b.csv", branch))
    return rud.build_diff_rows(a, b)


def by_name(rows: list[rud.DiffRow]) -> dict[str, rud.DiffRow]:
    return {str(r["mangled_name"]): r for r in rows}


def report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    base: list[dict[str, str]],
    branch: list[dict[str, str]],
    sort_cols: Sequence[str] = ("VGPRs",),
    top_n: int = 10,
    match: str | None = None,
) -> str:
    """The text report on two CSVs' rows, as main() prints it."""
    a = rud.load(write_csv(tmp_path / "a.csv", base))
    b = rud.load(write_csv(tmp_path / "b.csv", branch))
    rud.print_report(
        rud.build_diff_rows(a, b),
        list(sort_cols),
        top_n,
        ("aaaa", "bbbb"),
        rud.build_step_counts(a, b),
        re.compile(match, re.IGNORECASE) if match else None,
    )
    return capsys.readouterr().out


def test_match_key_name_strips_the_intern_suffix() -> None:
    assert rud.match_key_name("_Z1kv.intern.deadbeef01") == "_Z1kv"
    assert rud.match_key_name("_Z1kv") == "_Z1kv"
    assert rud.match_key_name("_Z1kv.intern.notahash") == "_Z1kv.intern.notahash"


def test_common_added_removed(tmp_path: Path) -> None:
    rows = by_name(
        diff(
            tmp_path,
            [kernel("same", VGPRs="10"), kernel("gone", VGPRs="7")],
            [kernel("same", VGPRs="16"), kernel("new", VGPRs="3")],
        )
    )
    assert rows["same"]["status"] == "common"
    assert rows["same"]["VGPRs_delta"] == 6
    # A delta needs both sides; a one-sided row keeps the value it has.
    assert rows["gone"]["status"] == "removed"
    assert (rows["gone"]["VGPRs_baseline"], rows["gone"]["VGPRs_branch"]) == (7, "")
    assert rows["gone"]["VGPRs_delta"] == ""
    assert rows["new"]["status"] == "added"
    assert (rows["new"]["VGPRs_baseline"], rows["new"]["VGPRs_branch"]) == ("", 3)
    assert rows["new"]["VGPRs_delta"] == ""


def test_intern_suffix_change_still_pairs(tmp_path: Path) -> None:
    (row,) = diff(
        tmp_path,
        [kernel("_Z1kv.intern.aaaa", VGPRs="8")],
        [kernel("_Z1kv.intern.bbbb", VGPRs="9")],
    )
    assert row["status"] == "common"
    assert row["VGPRs_delta"] == 1


def test_value_on_one_side_only_is_unknown_not_zero(tmp_path: Path) -> None:
    (row,) = diff(tmp_path, [kernel("k", VGPRs="64")], [kernel("k", VGPRs="")])
    assert row["VGPRs_delta"] == ""
    assert rud.delta_of(row, "VGPRs") is None


def test_empty_on_both_sides_is_no_change(tmp_path: Path) -> None:
    (row,) = diff(tmp_path, [kernel("k", AGPRs="")], [kernel("k", AGPRs="")])
    assert rud.delta_of(row, "AGPRs") == 0


def test_occurrence_pairing_ignores_emission_order(tmp_path: Path) -> None:
    # Same multiset of occurrences, emitted in the opposite order: no change.
    a = [
        kernel("k", VGPRs="32", DynamicStack="False"),
        kernel("k", VGPRs="32", DynamicStack="True"),
        kernel("k", VGPRs="64"),
    ]
    rows = diff(tmp_path, a, list(reversed(a)))
    assert len(rows) == 3
    for r in rows:
        assert all(rud.delta_of(r, c) == 0 for c in rud.NUMERIC_COLS)
        assert r["DynamicStack_changed"] is False
        assert r["count_mismatch"] is False


def test_occurrence_count_mismatch_is_flagged(tmp_path: Path) -> None:
    rows = diff(tmp_path, [kernel("k"), kernel("k", VGPRs="4")], [kernel("k")])
    assert all(r["count_mismatch"] is True for r in rows)
    assert sorted(str(r["status"]) for r in rows) == ["common", "removed"]


def test_unresolved_values_are_an_unknown_change(tmp_path: Path) -> None:
    unresolved = {"VGPRs": "", "unresolved": "VGPRs"}
    rows = by_name(
        diff(
            tmp_path,
            [kernel("both", **unresolved), kernel("now", VGPRs="8")],
            [kernel("both", **unresolved), kernel("now", **unresolved)],
        )
    )
    # Unlike a value neither side has, an unresolved one is not "no change".
    assert rows["both"]["VGPRs_delta"] == ""
    assert rows["now"]["VGPRs_delta"] == ""
    assert rows["both"]["TotalSGPRs_delta"] == 0


# A library kernel that every executable's device link code-generates again
# (-fgpu-rdc), plus one -O0 compile of it in a test: the link copies shrink,
# the -O0 one doesn't change.
def rdc_kernel(origin: str, vgprs: str) -> dict[str, str]:
    return kernel("barrier_all", VGPRs=vgprs, origin=origin)


RDC_BASELINE = [
    rdc_kernel("Linking HIP executable app_a", "16"),
    rdc_kernel("Linking HIP executable app_b", "16"),
    rdc_kernel("Building HIP object tester.o", "40"),
]
RDC_BRANCH = [
    rdc_kernel("Linking HIP executable app_a", "11"),
    rdc_kernel("Linking HIP executable app_b", "11"),
    rdc_kernel("Building HIP object tester.o", "40"),
]


def test_occurrences_pair_by_build_step_and_merge(tmp_path: Path) -> None:
    rows = diff(tmp_path, RDC_BASELINE, RDC_BRANCH)
    summary = sorted(
        (r["VGPRs_delta"], r["occurrences"], r["origin"], r["count_mismatch"])
        for r in rows
    )
    assert summary == [
        (
            -5,
            2,
            "Linking HIP executable app_a; Linking HIP executable app_b",
            False,
        ),
        (0, 1, "Building HIP object tester.o", False),
    ]


def test_occurrences_without_build_steps_pair_by_least_change(tmp_path: Path) -> None:
    def no_origin(rows: list[dict[str, str]]) -> list[dict[str, str]]:
        return [{**r, "origin": ""} for r in rows]

    # Branch order puts the -O0 copy first; pairing must not follow order.
    rows = diff(
        tmp_path, no_origin(RDC_BASELINE), no_origin(list(reversed(RDC_BRANCH)))
    )
    assert sorted((r["VGPRs_delta"], r["occurrences"]) for r in rows) == [
        (-5, 2),
        (0, 1),
    ]


def test_a_build_step_only_one_side_has_pairs_by_least_change(
    tmp_path: Path,
) -> None:
    # The branch renamed app_b to app_c: its copy still pairs with app_b's.
    branch = [
        {**r, "origin": r["origin"].replace("app_b", "app_c")} for r in RDC_BRANCH
    ]
    rows = diff(tmp_path, RDC_BASELINE, branch)
    assert sorted((r["status"], r["VGPRs_delta"]) for r in rows) == [
        ("common", -5),
        ("common", 0),
    ]


def test_an_extra_occurrence_is_added_with_a_count_mismatch(tmp_path: Path) -> None:
    rows = diff(
        tmp_path,
        RDC_BASELINE,
        RDC_BRANCH + [rdc_kernel("Linking HIP executable app_new", "11")],
    )
    (added,) = [r for r in rows if r["status"] == "added"]
    assert added["origin"] == "Linking HIP executable app_new"
    assert all(r["count_mismatch"] is True for r in rows)
    assert (added["occurrence_count_baseline"], added["occurrence_count_branch"]) == (
        3,
        4,
    )


def test_min_cost_assignment_matches_brute_force() -> None:
    for seed in range(200):
        rng = random.Random(seed)
        n = rng.randint(1, 5)
        m = rng.randint(n, 6)
        cost = [[rng.randint(0, 20) for _ in range(m)] for _ in range(n)]
        assigned = rud._min_cost_assignment(cost)
        assert len(set(assigned)) == n
        best = min(
            sum(cost[i][j] for i, j in enumerate(cols))
            for cols in itertools.permutations(range(m), n)
        )
        assert sum(cost[i][j] for i, j in enumerate(assigned)) == best, cost


def test_dynamic_stack_change_is_unknown_as_a_delta_is(tmp_path: Path) -> None:
    unresolved = {"DynamicStack": "", "unresolved": "DynamicStack"}
    rows = by_name(
        diff(
            tmp_path,
            [
                kernel("flip"),
                kernel("same"),
                kernel("neither", DynamicStack=""),
                kernel("one_side"),
                kernel("now_unresolved"),
                kernel("unresolved", **unresolved),
                kernel("gone"),
            ],
            [
                kernel("flip", DynamicStack="True"),
                kernel("same"),
                kernel("neither", DynamicStack=""),
                kernel("one_side", DynamicStack=""),
                kernel("now_unresolved", **unresolved),
                kernel("unresolved", **unresolved),
                kernel("new"),
            ],
        )
    )
    assert {name: r["DynamicStack_changed"] for name, r in rows.items()} == {
        "flip": True,
        "same": False,
        # Neither side reports it: no change.
        "neither": False,
        # A value on one side only, an unresolved one, or a kernel only one
        # side has: unknown.
        "one_side": "",
        "now_unresolved": "",
        "unresolved": "",
        "gone": "",
        "new": "",
    }


def test_write_csv_orders_by_abs_delta(tmp_path: Path) -> None:
    rows = diff(
        tmp_path,
        [kernel("a", VGPRs="10"), kernel("b", VGPRs="10"), kernel("c", VGPRs="10")],
        [kernel("a", VGPRs="12"), kernel("b", VGPRs="2"), kernel("c", VGPRs="")],
    )
    out = tmp_path / "d.csv"
    ordered = rud.write_csv(rows, out, "VGPRs")
    # |-8| > |+2| > unknown
    assert [r["mangled_name"] for r in ordered] == ["b", "a", "c"]
    written = read_csv(out)
    assert [r["mangled_name"] for r in written] == ["b", "a", "c"]
    assert written[2]["VGPRs_delta"] == ""
    assert written[0]["DynamicStack_changed"] == "False"


def test_report_lists_stack_only_unknown_and_pinned_kernels(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = report(
        tmp_path,
        capsys,
        [
            kernel("grew", VGPRs="10"),
            kernel("stackflip"),
            kernel("lost_value", VGPRs="10"),
            kernel("pinme", VGPRs="1"),
        ],
        [
            kernel("grew", VGPRs="20"),
            kernel("stackflip", DynamicStack="True"),
            kernel("lost_value", VGPRs=""),
            kernel("pinme", VGPRs="1"),
        ],
        match="PINME",
    )
    assert out.startswith(
        "aaaa -> bbbb: 4 kernels on both sides, 0 added, 0 removed\n"
        "  VGPRs:                      1 kernels changed, 1 with an unknown change\n"
        "  Dynamic-stack usage:        1 kernels flipped\n"
    )
    assert (
        "\n1 kernels matching --match 'PINME', pinned regardless of delta:\n\n"
        "      0 VGPRs  gfx950/default  pinme\n"
    ) in out
    assert "Top 1 of 1 kernels by |VGPRs delta|" in out
    assert "VGPRs                     10 -> 20    (+10)" in out
    # A flip is not a change of the column the report is ranked by: its
    # kernel heads it alone.
    assert (
        "\n1 kernels whose dynamic-stack usage flipped:\n\n"
        "  gfx950/default  stackflip\n"
        "      Dynamic Stack          False -> True  (kernel gained"
    ) in out
    assert (
        "\n1 kernels whose VGPRs change is unknown: a side has no value, or its "
        "value is unknown (unresolved by LLVM until the code object is finished, "
        "or by the project's collector):\n\n"
        "      ? VGPRs  gfx950/default  lost_value\n"
        "      VGPRs                     10 -> -     (unknown: a value is missing "
        "or unresolved)\n"
    ) in out


def test_report_lists_unknown_dynamic_stack_changes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A collector's fallback rows: their dynamic stack is unknown.
    unresolved = {"DynamicStack": "", "unresolved": "DynamicStack"}
    out = report(
        tmp_path,
        capsys,
        [kernel("flip"), kernel("fallback_a"), kernel("fallback_b"), kernel("pinme")],
        [
            kernel("flip", DynamicStack="True"),
            kernel("fallback_a", **unresolved),
            kernel("fallback_b", **unresolved),
            kernel("pinme", **unresolved),
        ],
        top_n=1,
        match="pinme",
    )
    assert (
        "  Dynamic-stack usage:        1 kernels flipped, 3 with an unknown change\n"
        in out
    )
    unknown_change = (
        "      Dynamic Stack          False -> -     (unknown: a value is missing "
        "or unresolved)\n"
    )
    assert f"      0 VGPRs  gfx950/default  pinme\n{unknown_change}" in out
    # Like a column's unknown changes: the first --top of those not pinned.
    assert out.endswith(
        "\nFirst 1 of 2 kernels whose dynamic-stack change is unknown: a side has "
        "no value, or its value is unknown (unresolved by LLVM until the code "
        "object is finished, or by the project's collector):\n\n"
        f"  gfx950/default  fallback_a\n{unknown_change}"
    )


def test_report_headings_count_rows_or_kernels_alike(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # barrier_all's device-link copies and its -O0 copy change differently,
    # all of them gaining a dynamic stack: two rows of one kernel.
    branch = [
        kernel("barrier_all", VGPRs=vgprs, origin=origin, DynamicStack="True")
        for origin, vgprs in (
            ("Linking HIP executable app_a", "11"),
            ("Linking HIP executable app_b", "11"),
            ("Building HIP object tester.o", "44"),
        )
    ]
    base = RDC_BASELINE + [kernel("k", VGPRs="8")]
    branch += [kernel("k", VGPRs="9")]
    out = report(tmp_path, capsys, base, branch, top_n=2)
    assert "\nTop 2 of 3 rows (2 kernels) by |VGPRs delta|" in out
    assert (
        "\n2 rows (1 kernels) whose dynamic-stack usage flipped:\n\n"
        "  gfx950/default  barrier_all\n"
        "      built by               Linking HIP executable app_a (+1 more)\n"
    ) in out
    out = report(tmp_path, capsys, base, branch, top_n=1, match="barrier")
    assert (
        "\nFirst 1 of 2 rows (1 kernels) matching --match 'barrier', pinned "
        "regardless of delta:\n"
    ) in out
    assert (
        "\nTop 1 of 2 kernels by |VGPRs delta| (baseline -> branch, all non-zero "
        "deltas shown; 1 more pinned above):\n"
    ) in out
    assert "\n1 kernels whose dynamic-stack usage flipped:\n" in out


def test_report_covers_every_column_and_says_the_rest_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = report(
        tmp_path,
        capsys,
        RDC_BASELINE + [kernel("sgprs", TotalSGPRs="30"), kernel("gone")],
        RDC_BRANCH
        + [rdc_kernel("Linking HIP executable app_c", "11")]
        + [kernel("sgprs", TotalSGPRs="34"), kernel("new")],
        sort_cols=("VGPRs", "TotalSGPRs", "LDSBytesPerBlock"),
        match="gone",
    )
    assert (
        "  VGPRs:                      1 kernels changed\n"
        "  SGPRs:                      1 kernels changed\n"
        "  LDS [B/block]:              0 kernels changed\n"
        "  Dynamic-stack usage:        0 kernels flipped\n"
    ) in out
    for once in (
        "Occupancy [waves/SIMD] is derived from",
        "Some kernels are code-generated by several build steps",
        "\n1 kernels matching --match 'gone', pinned regardless of delta:\n",
        "Added kernels (1):",
        "Removed kernels (1):",
        "\n1 kernels built a different number of times (+/-: the build steps",
    ):
        assert out.count(once) == 1, once
    # A section per changed column, in --sort-by order; none for LDS.
    vgprs = out.index("Top 1 of 1 kernels by |VGPRs delta|")
    sgprs = out.index("Top 1 of 1 kernels by |SGPRs delta|")
    assert vgprs < sgprs < out.index("Added kernels")
    assert "+    4 SGPRs  gfx950/default  sgprs\n" in out[sgprs:]
    assert "|LDS [B/block] delta|" not in out
    assert "No non-zero" not in out and "Wrote" not in out


def test_report_says_so_when_every_changed_kernel_is_pinned(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = [kernel("lib", VGPRs="16"), kernel("other", VGPRs="8")]
    out = report(
        tmp_path,
        capsys,
        base,
        [kernel("lib", VGPRs="20"), kernel("other", VGPRs="8")],
        match="lib",
    )
    assert "VGPRs                     16 -> 20    (+4)" in out
    assert out.endswith("\nVGPRs: every changed kernel is pinned above.\n")
    assert "No non-zero" not in out


def test_report_lists_changes_pinned_above_only_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = [kernel("lib_a", VGPRs="16"), kernel("lib_b", VGPRs="8")]
    branch = [kernel("lib_a", VGPRs="20"), kernel("lib_b", VGPRs="10")]
    out = report(tmp_path, capsys, base, branch, match="lib_a")
    assert out.count("gfx950/default  lib_a") == 1
    assert (
        "Top 1 of 1 kernels by |VGPRs delta| (baseline -> branch, all non-zero "
        "deltas shown; 1 more pinned above):\n\n"
        "  +    2 VGPRs  gfx950/default  lib_b\n"
    ) in out
    # A pinned row the --top cap leaves out of the pinned block is listed
    # with the other changes.
    out = report(tmp_path, capsys, base, branch, top_n=1, match="lib")
    assert "First 1 of 2 kernels matching --match 'lib', pinned regardless" in out
    assert out.count("gfx950/default  lib_a") == 1
    assert "Top 1 of 1 kernels by |VGPRs delta|" in out
    assert "+    2 VGPRs  gfx950/default  lib_b\n" in out


def test_report_names_the_build_steps_of_repeated_kernels(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = report(tmp_path, capsys, RDC_BASELINE, RDC_BRANCH)
    assert out.startswith(
        "aaaa -> bbbb: 1 kernels on both sides (2 rows), 0 added, 0 removed\n"
        "  VGPRs:                      1 kernels changed\n"
    )
    assert "-5 VGPRs  gfx950/default  barrier_all\n" in out
    assert "built by               Linking HIP executable app_a (+1 more)" in out
    assert "built a different number of times" not in out


def test_report_tells_new_kernels_from_new_builds_of_a_kernel(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = report(
        tmp_path,
        capsys,
        RDC_BASELINE + [kernel("gone")],
        RDC_BRANCH
        + [rdc_kernel("Linking HIP executable app_c", "11"), kernel("brand_new")],
    )
    assert out.startswith(
        "aaaa -> bbbb: 1 kernels on both sides (3 rows), 1 added, 1 removed, "
        "1 built a different number of times\n"
    )
    # The extra build of barrier_all is neither a new nor a deleted kernel.
    assert "Added kernels (1):\n  gfx950/default  brand_new\n" in out
    assert "Removed kernels (1):\n  gfx950/default  gone\n" in out
    assert (
        "  gfx950/default  barrier_all  3 -> 4 times\n"
        "      + Linking HIP executable app_c\n"
    ) in out


def test_report_names_added_and_removed_kernels(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = report(
        tmp_path,
        capsys,
        # One kernel built twice, with different numbers: two rows.
        [kernel("gone", VGPRs="4"), kernel("gone", VGPRs="8")],
        [kernel(f"new_{i}") for i in (3, 1, 2)],
        sort_cols=("TotalSGPRs", "VGPRs"),
        top_n=2,
    )
    assert out.startswith(
        "aaaa -> bbbb: 0 kernels on both sides, 3 added, 1 removed (2 rows)\n"
    )
    assert (
        "\nAdded kernels (3):\n"
        "  gfx950/default  new_1\n"
        "  gfx950/default  new_2\n"
        "  ... and 1 more (see res_diff_TotalSGPRs.csv / the dashboard)\n"
        "\nRemoved kernels (1):\n"
        "  gfx950/default  gone  (built 2 times)\n"
    ) in out


def test_report_lists_every_build_step_that_differs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def steps(*origins: str) -> list[dict[str, str]]:
        return [rdc_kernel(o, "16") for o in origins]

    # Least change pairs app_b with one of app_c/app_d; all three differ.
    out = report(
        tmp_path,
        capsys,
        steps("app_a", "app_b"),
        steps("app_a", "app_c", "app_d"),
    )
    assert out.endswith(
        "\n  gfx950/default  barrier_all  2 -> 3 times\n"
        "      + app_c\n"
        "      + app_d\n"
        "      - app_b\n"
    )
    # A step both sides have, a different number of times; occurrences
    # without a build step; at most 3 lines per sign.
    out = report(
        tmp_path,
        capsys,
        steps("app_a", "", "", "s1"),
        steps("app_a", "app_a", "", "s2", "s3", "s4", "s5"),
    )
    assert out.endswith(
        "\n  gfx950/default  barrier_all  4 -> 7 times\n"
        "      + app_a (1 -> 2 times)\n"
        "      + s2\n"
        "      + s3\n"
        "      + ... (2 more)\n"
        "      - (no build step) (2 -> 1 times)\n"
        "      - s1\n"
    )


def test_chart_labels_tell_instantiations_and_build_steps_apart() -> None:
    def row(
        name: str, origin: str = "", n: int = 1, config: str = "default"
    ) -> rud.DiffRow:
        return {
            "arch": "gfx950",
            "build_config": config,
            "mangled_name": name,
            "demangled_name": name,
            "origin": origin,
            "occurrence_count_baseline": n,
            "occurrence_count_branch": n,
        }

    # Template arguments tell these apart: no parameter list needed.
    labels = rud.chart_labels(
        [row("void k<int>(int*) (.intern.ab12)"), row("void k<float>(int*)")], set()
    )
    assert labels == ["k<int>", "k<float>"]
    # Overloads differ only in their parameters: keep them.
    assert rud.chart_labels([row("f(int)"), row("f(float)")], set()) == [
        "f(int)",
        "f(float)",
    ]
    # One kernel charted twice: its build steps; pinned: a star; and the
    # arch/config once the rows have more than one.
    labels = rud.chart_labels(
        [
            row("g()", "Linking app_a", 2),
            row("g()", "Building t.o", 2, config="other"),
        ],
        {("gfx950", "default", "g()")},
    )
    assert labels == [
        "★ g\n(Linking app_a)\n[gfx950/default]",
        "g\n(Building t.o)\n[gfx950/other]",
    ]


def test_short_commit_keeps_the_extra_args_suffix() -> None:
    assert rud.short_commit("0123456789abcdef-DFOO_ON_1234567") == (
        "0123456789-DFOO_ON_1234567"
    )
    assert rud.short_commit("0123456789abcdef", 4) == "0123"
    assert rud.short_commit("") == ""


def test_cli(tmp_path: Path) -> None:
    # Each column ranks its own CSV: a's VGPRs and b's SGPRs changed most.
    a = write_csv(
        tmp_path / "a.csv",
        [
            kernel("a", VGPRs="10", TotalSGPRs="10", commit="aaaa"),
            kernel("b", VGPRs="10", TotalSGPRs="10", commit="aaaa"),
        ],
    )
    b = write_csv(
        tmp_path / "b.csv",
        [
            kernel("a", VGPRs="30", TotalSGPRs="11", commit="bbbb"),
            kernel("b", VGPRs="11", TotalSGPRs="40", commit="bbbb"),
        ],
    )
    out = tmp_path / "out"
    p = run_tool(
        "resource_usage_diff.py",
        *("--baseline", a, "--branch", b, "--out-dir", out, "--no-chart"),
    )
    assert p.returncode == 0, p.stderr
    # stdout is the one report on every column, in NUMERIC_COLS order.
    assert p.stdout.startswith(
        "aaaa -> bbbb: 2 kernels on both sides, 0 added, 0 removed\n"
        "  SGPRs:                      2 kernels changed\n"
        "  VGPRs:                      2 kernels changed\n"
    )
    assert "Wrote" not in p.stdout
    assert "Wrote 2 rows each to" in p.stderr
    assert sorted(f.name for f in out.iterdir()) == sorted(
        f"res_diff_{c}.csv" for c in rud.NUMERIC_COLS
    )
    vgprs = read_csv(out / "res_diff_VGPRs.csv")
    assert [(r["mangled_name"], r["VGPRs_delta"]) for r in vgprs] == [
        ("a", "20"),
        ("b", "1"),
    ]
    sgprs = read_csv(out / "res_diff_TotalSGPRs.csv")
    assert [r["mangled_name"] for r in sgprs] == ["b", "a"]


def test_cli_rejects_a_bad_match_regex(tmp_path: Path) -> None:
    a = write_csv(tmp_path / "a.csv", [kernel("k")])
    p = run_tool(
        "resource_usage_diff.py",
        *("--baseline", a, "--branch", a, "--out-dir", tmp_path / "out"),
        *("--match", "("),
    )
    assert p.returncode != 0
    assert "invalid --match regex" in p.stderr


@pytest.mark.parametrize("top", ["0", "-1"])
def test_cli_rejects_a_top_below_1(tmp_path: Path, top: str) -> None:
    a = write_csv(tmp_path / "a.csv", [kernel("k")])
    p = run_tool(
        "resource_usage_diff.py",
        *("--baseline", a, "--branch", a, "--out-dir", tmp_path / "out"),
        *("--top", top),
    )
    assert p.returncode == 2
    assert f"argument --top: must be at least 1, not {top}\n" in p.stderr
    assert not (tmp_path / "out").exists()


def test_cli_without_a_working_matplotlib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An installed matplotlib that fails to import, as one built against
    # another numpy does: still the report and the CSVs, only no charts.
    broken = tmp_path / "site" / "matplotlib"
    broken.mkdir(parents=True)
    (broken / "__init__.py").write_text(
        'raise ImportError("numpy.core.multiarray failed to import")\n'
    )
    monkeypatch.setenv("PYTHONPATH", str(broken.parent))
    a = write_csv(tmp_path / "a.csv", [kernel("k", VGPRs="10")])
    b = write_csv(tmp_path / "b.csv", [kernel("k", VGPRs="12")])
    out = tmp_path / "out"
    p = run_tool(
        "resource_usage_diff.py",
        *("--baseline", a, "--branch", b, "--out-dir", out),
    )
    assert p.returncode == 0, p.stderr
    assert p.stdout.startswith("c -> c: 1 kernels on both sides")
    assert sorted(f.name for f in out.iterdir()) == sorted(
        f"res_diff_{c}.csv" for c in rud.NUMERIC_COLS
    )
    assert p.stderr.count("matplotlib") == 1
    assert (
        "matplotlib not available (numpy.core.multiarray failed to import); "
        "skipping the charts\n"
    ) in p.stderr


@pytest.mark.parametrize("sort_by", ["VGPRs", "OccupancyWavesPerSIMD"])
def test_chart(tmp_path: Path, sort_by: str) -> None:
    pytest.importorskip("matplotlib")
    a = write_csv(
        tmp_path / "a.csv",
        [kernel("k", VGPRs="10", OccupancyWavesPerSIMD="8"), kernel("p")],
    )
    b = write_csv(
        tmp_path / "b.csv",
        [kernel("k", VGPRs="", OccupancyWavesPerSIMD="4"), kernel("p")],
    )
    p = run_tool(
        "resource_usage_diff.py",
        *("--baseline", a, "--branch", b, "--out-dir", tmp_path),
        *("--sort-by", sort_by, "--match", "^p$"),
    )
    assert p.returncode == 0, p.stderr
    assert (tmp_path / f"res_diff_{sort_by}.png").read_bytes().startswith(b"\x89PNG")


def test_plain_text() -> None:
    assert rud.plain_text("k$_$ caf\u00e9") == "k\\$_\\$ caf\u00e9"
    assert rud.plain_text("k_\udcffz") == "k_\\xffz"


def test_chart_of_names_that_are_not_plain_text(tmp_path: Path) -> None:
    # Names matplotlib would take for TeX math ('$...$', which it cannot
    # parse), or cannot draw (a byte that is not UTF-8, held as U+DCXX), in a
    # name or in the build step of a kernel charted twice: drawn as they are.
    pytest.importorskip("matplotlib")
    steps = ["Building HIP object caf\udce9.o", "Building HIP object b.o"]

    def rows(vgprs: str) -> list[dict[str, str]]:
        return [kernel(n, VGPRs=vgprs) for n in ("k$_$", "k_\udcffz")] + [
            kernel("h", VGPRs=vgprs, origin=step) for step in steps
        ]

    a = write_csv(tmp_path / "a.csv", rows("10"))
    b = write_csv(tmp_path / "b.csv", rows("12"))
    p = run_tool(
        "resource_usage_diff.py",
        *("--baseline", a, "--branch", b, "--out-dir", tmp_path, "--sort-by", "VGPRs"),
    )
    assert p.returncode == 0, p.stderr
    assert (tmp_path / "res_diff_VGPRs.png").read_bytes().startswith(b"\x89PNG")


def test_cli_charts_the_columns_that_changed(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    a = write_csv(tmp_path / "a.csv", [kernel("k", VGPRs="10", AGPRs="4")])
    b = write_csv(tmp_path / "b.csv", [kernel("k", VGPRs="12", AGPRs="4")])
    out = tmp_path / "out"
    p = run_tool(
        "resource_usage_diff.py",
        *("--baseline", a, "--branch", b, "--out-dir", out),
        *("--sort-by", "VGPRs", "AGPRs", "LDSBytesPerBlock"),
    )
    assert p.returncode == 0, p.stderr
    assert sorted(f.name for f in out.iterdir()) == [
        "res_diff_AGPRs.csv",
        "res_diff_LDSBytesPerBlock.csv",
        "res_diff_VGPRs.csv",
        "res_diff_VGPRs.png",
    ]
    assert f"Wrote {out / 'res_diff_VGPRs.png'}\n" in p.stderr
    assert "No changed kernels to chart by AGPRs, LDSBytesPerBlock" in p.stderr
    assert "Wrote" not in p.stdout and "chart" not in p.stdout


def test_chart_labels_an_unknown_change_without_bars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("matplotlib")
    from matplotlib.axes import Axes
    from matplotlib.text import Text

    labels: list[str] = []
    text = Axes.text

    def record(self: Axes, x: float, y: float, s: str, **kwargs: Any) -> Text:
        labels.append(s)
        return text(self, x, y, s, **kwargs)

    monkeypatch.setattr(Axes, "text", record)
    # An indirect call leaves the register counts and occupancy unresolved
    # on both sides; another kernel's AGPRs become unresolved.
    unresolved = "TotalSGPRs VGPRs AGPRs OccupancyWavesPerSIMD"
    indirect = {c: "" for c in unresolved.split()}
    indirect["unresolved"] = unresolved
    rows = diff(
        tmp_path,
        [
            kernel("k_indirect", ScratchBytesPerLane="16", **indirect),
            kernel("k_agprs", ScratchBytesPerLane="8"),
        ],
        [
            kernel("k_indirect", ScratchBytesPerLane="48", **indirect),
            kernel("k_agprs", ScratchBytesPerLane="4", AGPRs="", unresolved="AGPRs"),
        ],
    )
    col = "ScratchBytesPerLane"
    assert rud.make_chart(
        rud.rank_rows(rows, col), col, tmp_path / "c.png", 10, "aaaa", "bbbb"
    )
    # Panel by panel, each bottom (k_agprs) to top (k_indirect). Only a
    # known 0 -> 0 goes without a label.
    assert labels == [
        *("8→4", "16→48"),  # Scratch
        "?→?",  # VGPRs
        "?→?",  # SGPRs
        *("0→?", "?→?"),  # AGPRs
        "?→?",  # Occupancy
    ]
