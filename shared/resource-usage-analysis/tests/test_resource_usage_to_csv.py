###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""resource_usage_to_csv.py: remark log -> one CSV row per kernel."""

import subprocess
from pathlib import Path

import pytest

import resource_usage_to_csv as rtc
from conftest import needs_rocm, read_csv, run_tool
from resource_call_tree import AsmModel


def block(
    loc: str,
    name: str,
    vgprs: int = 10,
    dyn: str = "False",
    form: str = "bare",
    **extra: str,
) -> list[str]:
    """One kernel's remark block in one of the three forms clang prints."""
    fields = [
        ("Function Name", name),
        ("TotalSGPRs", "20"),
        ("VGPRs", str(vgprs)),
        ("AGPRs", "0"),
        ("ScratchSize [bytes/lane]", "0"),
        ("Dynamic Stack", dyn),
        ("Occupancy [waves/SIMD]", "8"),
        ("SGPRs Spill", "0"),
        ("VGPRs Spill", "0"),
        ("LDS Size [bytes/block]", "0"),
    ]
    fields = [(k, extra.get(k, v)) for k, v in fields]
    lines = []
    for k, v in fields:
        indent = "" if k == "Function Name" else "    "
        text = f"{indent}{k}: {v}"
        if form == "bare":
            lines.append(f"{loc}: {text}")
        elif form == "tagged":
            lines.append(
                f"{loc}: remark: {text} [-Rpass-analysis=kernel-resource-usage]"
            )
        elif form == "leading":
            lines.append(
                f"remark: {loc}: {text} [-Rpass-analysis=kernel-resource-usage]"
            )
        else:
            raise AssertionError(form)
    return lines


def test_bare_block_fills_every_column() -> None:
    (row,) = rtc.parse_lines(block("/src/a.hip:10:0", "_Z3fooPi", vgprs=42))
    assert row == {
        "source_file": "/src/a.hip",
        "line": "10",
        "mangled_name": "_Z3fooPi",
        "TotalSGPRs": "20",
        "VGPRs": "42",
        "AGPRs": "0",
        "ScratchBytesPerLane": "0",
        "DynamicStack": "False",
        "OccupancyWavesPerSIMD": "8",
        "SGPRsSpill": "0",
        "VGPRsSpill": "0",
        "LDSBytesPerBlock": "0",
        "origin": "",
    }


def test_origin_is_the_latest_build_step() -> None:
    lines = [
        *block("/src/a.hip:1:0", "k_before"),
        "[ 10%] Building HIP object CMakeFiles/lib.dir/a.hip.o",
        *block("/src/a.hip:2:0", "k_make"),
        "[20/300] Linking HIP executable bin/app",
        *block("/src/a.hip:3:0", "k_ninja"),
        *block("/src/a.hip:4:0", "k_same_step"),
    ]
    origins = {r["mangled_name"]: r["origin"] for r in rtc.parse_lines(lines)}
    assert origins == {
        "k_before": "",
        "k_make": "Building HIP object CMakeFiles/lib.dir/a.hip.o",
        "k_ninja": "Linking HIP executable bin/app",
        "k_same_step": "Linking HIP executable bin/app",
    }


# What clang prints for a kernel that makes an indirect call (and, without
# -fgpu-rdc, for one calling an external function): its registers and
# occupancy are only known once the code object is finished.
INDIRECT_CALL_BLOCK = [
    f"/src/k.hip:5:0: remark: {text} [-Rpass-analysis=kernel-resource-usage]"
    for text in (
        "Function Name: _Z10k_indirectPii",
        "    TotalSGPRs: .L_Z10k_indirectPii.numbered_sgpr+6",
        "    VGPRs: .L_Z10k_indirectPii.num_vgpr",
        "    AGPRs: .L_Z10k_indirectPii.num_agpr",
        "    ScratchSize [bytes/lane]: 0",
        "    Dynamic Stack: True",
        "    Occupancy [waves/SIMD]: occupancy(8, 8, 512, 8, 800, 16, 16, "
        "max(.L_Z10k_indirectPii.numbered_sgpr+extrasgprs(.L_Z10k_indirectPii.uses_vcc, "
        ".L_Z10k_indirectPii.uses_flat_scratch, 1), 1, 0), "
        "max(totalnumvgprs(.L_Z10k_indirectPii.num_agpr, .L_Z10k_indirectPii.num_vgpr), 1, 0))",
        "    SGPRs Spill: 0",
        "    VGPRs Spill: 0",
        "    LDS Size [bytes/block]: 0",
    )
]


def test_unresolved_values_are_empty_and_listed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    (row,) = rtc.parse_lines(INDIRECT_CALL_BLOCK)
    for col in ("TotalSGPRs", "VGPRs", "AGPRs", "OccupancyWavesPerSIMD"):
        assert col not in row
    assert row["unresolved"] == "TotalSGPRs VGPRs AGPRs OccupancyWavesPerSIMD"
    assert row["ScratchBytesPerLane"] == "0" and row["DynamicStack"] == "True"
    # A library function: what to tell the user is the caller's business.
    assert capsys.readouterr().err == ""


def test_cli_notes_unresolved_kernels(tmp_path: Path) -> None:
    log = _write_log(tmp_path / "log", INDIRECT_CALL_BLOCK)
    p = run_tool(
        "resource_usage_to_csv.py",
        *("--log", log, "--out", tmp_path / "o.csv", "--top", "0"),
        *("--arch", "gfx950", "--build-config", "default"),
    )
    assert p.returncode == 0, p.stderr
    assert "note: 1 kernel(s) make an indirect call" in p.stderr
    assert "k_indirect" in p.stderr
    (row,) = read_csv(tmp_path / "o.csv")
    assert row["VGPRs"] == "" and "VGPRs" in row["unresolved"].split()


def test_an_expression_without_resource_symbols_is_still_corruption(
    capsys: pytest.CaptureFixture[str],
) -> None:
    (row,) = rtc.parse_lines(block("/src/a.hip:1:0", "k", VGPRs="max(1, 2)"))
    assert "VGPRs" not in row and "unresolved" not in row
    assert "corrupted 'VGPRs' value" in capsys.readouterr().err


def test_strip_paths_removes_every_prefix_longest_first() -> None:
    text = "Linking HIP executable /b/x/app (from /b/lib.a)"
    assert (
        rtc.strip_paths(text, ["/b/", "/b/x/", ""])
        == "Linking HIP executable app (from lib.a)"
    )


@pytest.mark.parametrize("form", ["tagged", "leading"])
def test_remark_tagged_forms_parse_like_the_bare_form(form: str) -> None:
    bare = list(rtc.parse_lines(block("/src/a.hip:10:0", "k", vgprs=7)))
    other = list(rtc.parse_lines(block("/src/a.hip:10:0", "k", vgprs=7, form=form)))
    assert other == bare


def test_interleaved_blocks_are_routed_by_location() -> None:
    a = block("/src/a.hip:1:0", "ka", vgprs=11)
    b = block("/src/b.hip:2:0", "kb", vgprs=22)
    lines = [x for pair in zip(a, b) for x in pair]
    rows = {r["mangled_name"]: r for r in rtc.parse_lines(lines)}
    assert rows["ka"]["VGPRs"] == "11" and rows["ka"]["source_file"] == "/src/a.hip"
    assert rows["kb"]["VGPRs"] == "22" and rows["kb"]["source_file"] == "/src/b.hip"


def test_two_kernels_at_one_location_are_two_rows() -> None:
    lines = block("/src/t.hip:5:0", "k_int", vgprs=3) + block(
        "/src/t.hip:5:0", "k_float", vgprs=4
    )
    rows = list(rtc.parse_lines(lines))
    assert [(r["mangled_name"], r["VGPRs"]) for r in rows] == [
        ("k_int", "3"),
        ("k_float", "4"),
    ]


def test_corrupted_function_name_drops_the_block(
    capsys: pytest.CaptureFixture[str],
) -> None:
    lines = block("/src/a.hip:1:0", "k[ 70%] Building", vgprs=9)
    assert list(rtc.parse_lines(lines)) == []
    assert "corrupted 'Function Name:'" in capsys.readouterr().err


def test_corrupted_metric_drops_only_that_field(
    capsys: pytest.CaptureFixture[str],
) -> None:
    lines = block("/src/a.hip:1:0", "k", VGPRs="12 [ 70%] Building")
    (row,) = rtc.parse_lines(lines)
    assert "VGPRs" not in row
    assert row["TotalSGPRs"] == "20"
    assert "corrupted 'VGPRs' value" in capsys.readouterr().err


def test_function_name_without_metrics_is_discarded(
    capsys: pytest.CaptureFixture[str],
) -> None:
    lines = ["/src/a.hip:1:0: Function Name: lonely"]
    assert list(rtc.parse_lines(lines)) == []
    assert "no metrics attached" in capsys.readouterr().err


def test_unrelated_lines_are_ignored() -> None:
    lines = [
        "[ 70%] Building HIP object foo.o",
        "/src/a.hip:3:1: warning: something: else",
        *block("/src/a.hip:1:0", "k"),
        "ninja: build stopped",
    ]
    assert [r["mangled_name"] for r in rtc.parse_lines(lines)] == ["k"]


def test_names_clang_escapes_are_decoded(capsys: pytest.CaptureFixture[str]) -> None:
    # A byte that is not UTF-8, and a character clang cannot print, are
    # shown escaped; only what clang writes is decoded.
    printed = {
        "k_<0xFF>z": "k_\udcffz",
        "k_nel<U+0085>x": "k_nel\x85x",
        "k_<U+10FFFF>": "k_\U0010ffff",
        "k_<U+0001>": None,  # a control character
        "k_<0x41>": None,  # not how clang writes 'A'
        "k_<u+0085>": None,
    }
    lines = [x for i, n in enumerate(printed) for x in block(f"/s/a.hip:{i}:0", n)]
    names = [r["mangled_name"] for r in rtc.parse_lines(lines)]
    assert names == [n for n in printed.values() if n]
    err = capsys.readouterr().err
    assert [n for n in printed if f"{n!r}" in err] == [
        "k_<U+0001>",
        "k_<0x41>",
        "k_<u+0085>",
    ]


@pytest.mark.parametrize("form", ["bare", "tagged"])
def test_names_keep_what_str_strip_would_remove(form: str) -> None:
    # clang prints U+00A0 as it is; at the end of a bare line, too.
    (row,) = rtc.parse_lines(block("/s/a.hip:1:0", "k_nbsp\u00a0", form=form))
    assert row["mangled_name"] == "k_nbsp\u00a0"


def test_quoted_symbols_are_unresolved_values(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # LLVM quotes a symbol whose name is not ASCII letters, digits and _.$,
    # with '"' and '\' escaped.
    occupancy = (
        'occupancy(8, 8, 512, 8, 800, 16, 16, max(".Lk_caf\u00e9.numbered_sgpr"'
        '+extrasgprs(".Lk_caf\u00e9.uses_vcc", ".Lk_caf\u00e9.uses_flat_scratch", 1)'
        ", 1, 0), 1)"
    )
    lines = [
        line.replace(
            "Occupancy [waves/SIMD]: 8", f"Occupancy [waves/SIMD]: {occupancy}"
        )
        for line in block(
            "/s/a.hip:1:0",
            "k_caf\u00e9",
            TotalSGPRs='".Lk_caf\u00e9.numbered_sgpr"+6',
            VGPRs='".Lk_q\\"b\\\\s.num_vgpr"',
            AGPRs='".Lk_<0xFF>z.num_agpr"',
        )
    ]
    (row,) = rtc.parse_lines(lines)
    assert row["unresolved"] == "TotalSGPRs VGPRs AGPRs OccupancyWavesPerSIMD"
    assert capsys.readouterr().err == ""


def test_lines_end_at_a_newline_only(tmp_path: Path) -> None:
    # clang prints a '\r' in a name as it is: not a line break, and not a
    # character a symbol name has (see the next test). A file with "\r\n"
    # line breaks still reads.
    log = tmp_path / "log"
    log.write_bytes(
        "\n".join(block("/s/a.hip:1:0", "k_cr\rx", form="tagged")).encode()
        + b"\n"
        + "\r\n".join(block("/s/a.hip:2:0", "k_crlf", form="tagged")).encode()
        + b"\r\n"
    )
    p = run_tool(
        "resource_usage_to_csv.py",
        *("--log", log, "--out", tmp_path / "o.csv", "--top", "0"),
        *("--arch", "gfx950", "--build-config", "d"),
    )
    assert p.returncode == 0, p.stderr
    assert [r["mangled_name"] for r in read_csv(tmp_path / "o.csv")] == ["k_crlf"]
    assert "corrupted 'Function Name:' line at /s/a.hip:1 " in p.stderr


@needs_rocm
def test_names_as_clang_prints_them(tmp_path: Path, rocm_clang: str) -> None:
    # Kernels named by hand-written IR (or asm labels), each calling a
    # function of another module, so LLVM prints its registers as
    # expressions over its (quoted) symbols. The CSV has the names the
    # assembly has, but for a name with ASCII characters a symbol has not.
    names = {  # IR spelling -> (name, in the CSV)
        "k_caf\\C3\\A9": ("k_caf\u00e9", True),
        "k_\\FFz": ("k_\udcffz", True),
        "k_nel\\C2\\85x": ("k_nel\x85x", True),
        "k_ls\\E2\\80\\A8x": ("k_ls\u2028x", True),
        "k_nbsp\\C2\\A0": ("k_nbsp\u00a0", True),
        "k_q\\22b\\5Cs": ('k_q"b\\s', False),
        "k_cr\\0Dx": ("k_cr\rx", False),
        "k_ctl\\01x": ("k_ctl\x01x", False),
        "plain": ("plain", True),
    }
    ir = "declare void @ext(ptr addrspace(1))\n" + "".join(
        f'define amdgpu_kernel void @"{n}"(ptr addrspace(1) %p) {{\n'
        "  call void @ext(ptr addrspace(1) %p)\n  ret void\n}\n"
        for n in names
    )
    ll, asm = tmp_path / "k.ll", tmp_path / "k.s"
    ll.write_text(ir)
    p = subprocess.run(
        [rocm_clang, "-x", "ir", "--target=amdgcn-amd-amdhsa", "-mcpu=gfx950"]
        + ["-O1", "-S", "-Rpass-analysis=kernel-resource-usage"]
        + ["-fno-caret-diagnostics", str(ll), "-o", str(asm)],
        capture_output=True,
        check=True,
    )
    (tmp_path / "log").write_bytes(p.stderr)
    args = ("--arch", "gfx950", "--build-config", "d")
    rows = _to_csv(tmp_path / "log", tmp_path / "o.csv", *args)
    assert {r["mangled_name"] for r in rows} == {
        n for n, kept in names.values() if kept
    }
    assert {r["unresolved"] for r in rows} == {
        "TotalSGPRs VGPRs AGPRs OccupancyWavesPerSIMD"
    }
    assert sorted(AsmModel(str(asm)).kernels) == sorted(n for n, _ in names.values())


def _write_log(path: Path, lines: list[str]) -> Path:
    """lines as a build log, in UTF-8 (U+DCXX is the byte XX)."""
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", errors="surrogateescape")
    return path


def _to_csv(log: Path, out: Path, *extra: str) -> list[dict[str, str]]:
    p = run_tool(
        "resource_usage_to_csv.py",
        "--log",
        log,
        "--out",
        out,
        "--top",
        "0",
        *extra,
    )
    assert p.returncode == 0, p.stderr
    return read_csv(out)


def test_cli_writes_normalized_csv(tmp_path: Path) -> None:
    log = _write_log(
        tmp_path / "log",
        [
            "[ 50%] Building HIP object /work/build/a.o",
            *block("/work/wt/proj/src/a.hip:10:0", "_Z3fooPi", vgprs=42),
            *block("/work/build/gen/b.hip:3:0", "kb"),
        ],
    )
    rows = _to_csv(
        log,
        tmp_path / "out.csv",
        *("--arch", "gfx950", "--build-config", "default", "--commit", "abc"),
        *("--strip-prefix", "/work/", "--strip-prefix", "/work/wt/proj/"),
    )
    assert list(rows[0]) == rtc.FIELDS
    by_name = {r["mangled_name"]: r for r in rows}
    # The longest matching prefix is the one removed.
    assert by_name["_Z3fooPi"]["source_file"] == "src/a.hip"
    assert by_name["kb"]["source_file"] == "build/gen/b.hip"
    # The origin loses the prefixes wherever they are.
    assert {r["origin"] for r in rows} == {"Building HIP object build/a.o"}
    assert by_name["_Z3fooPi"]["demangled_name"] in ("foo(int*)", "_Z3fooPi")
    assert {r["arch"] for r in rows} == {"gfx950"}
    assert {r["commit"] for r in rows} == {"abc"}


def test_names_and_paths_keep_their_bytes(tmp_path: Path) -> None:
    # A UTF-8 identifier as clang mangles it, a byte that is not UTF-8 (in a
    # name, which clang shows as <0xFE>, a path and --out, which is printed):
    # the CSV and the output have them as they are, whatever the locale.
    log = _write_log(
        tmp_path / "log",
        [
            *block("/src/caf\u00e9.hip:1:0", "_Z7k_caf\u00e9Pi"),
            *block("/src/b\udcff.hip:2:0", "k_<0xFE>"),
        ],
    )
    out = tmp_path / "res-\udcff.csv"
    p = run_tool(
        "resource_usage_to_csv.py",
        *("--log", log, "--out", out, "--arch", "gfx950", "--build-config", "d"),
    )
    assert p.returncode == 0, p.stderr
    rows = read_csv(out)
    assert [(r["source_file"], r["mangled_name"]) for r in rows] == [
        ("/src/b\udcff.hip", "k_\udcfe"),
        ("/src/caf\u00e9.hip", "_Z7k_caf\u00e9Pi"),
    ]
    assert "k_\udcfe  (/src/b\udcff.hip:2)" in p.stdout


def test_cli_rerun_is_idempotent_and_keeps_repeat_occurrences(tmp_path: Path) -> None:
    # A header kernel emitted by two translation units: same location and
    # name, different resource usage. Both occurrences are kept.
    lines = block("/h/k.h:1:0", "k", vgprs=32) + block("/h/k.h:1:0", "k", vgprs=64)
    log = _write_log(tmp_path / "log", lines)
    out = tmp_path / "out.csv"
    args = ("--arch", "gfx950", "--build-config", "default")
    first = _to_csv(log, out, *args)
    second = _to_csv(log, out, *args)
    assert sorted(r["VGPRs"] for r in first) == ["32", "64"]
    assert second == first


def test_cli_update_keeps_rows_of_other_builds(tmp_path: Path) -> None:
    out = tmp_path / "out.csv"
    log1 = _write_log(tmp_path / "log1", block("/s/a.hip:1:0", "k", vgprs=5))
    log2 = _write_log(tmp_path / "log2", block("/s/a.hip:1:0", "k", vgprs=6))
    _to_csv(log1, out, "--arch", "gfx942", "--build-config", "default")
    rows = _to_csv(log2, out, "--arch", "gfx950", "--build-config", "default")
    assert {(r["arch"], r["VGPRs"]) for r in rows} == {("gfx942", "5"), ("gfx950", "6")}


def test_cli_fails_without_remarks(tmp_path: Path) -> None:
    log = _write_log(tmp_path / "log", ["nothing to see"])
    p = run_tool(
        "resource_usage_to_csv.py",
        *("--log", log, "--out", tmp_path / "o.csv"),
        *("--arch", "gfx950", "--build-config", "default"),
    )
    assert p.returncode != 0
    assert "no 'Function Name:' blocks" in p.stderr


@pytest.fixture
def fresh_demangler(monkeypatch: pytest.MonkeyPatch) -> None:
    """demangle_all() without the memo and warning state of earlier tests."""
    monkeypatch.setattr(rtc, "_DEMANGLED", {})
    monkeypatch.setattr(rtc, "_DEMANGLER_WARNED", False)


@pytest.mark.usefixtures("fresh_demangler")
@pytest.mark.parametrize(
    "tool, problem",
    [
        (None, "llvm-cxxfilt not found"),
        ("/bin/false", "/bin/false failed (exit 1)"),
        # Exits 0 but prints nothing: the names can't be matched up.
        ("/bin/true", "/bin/true did not give one line per name"),
    ],
)
def test_demangle_keeps_raw_names_and_warns_once_without_a_working_tool(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tool: str | None,
    problem: str,
) -> None:
    monkeypatch.setattr(rtc, "find_llvm_tool", lambda _name: tool)
    assert rtc.demangle_all(["_Z3fooi"]) == {"_Z3fooi": "_Z3fooi"}
    assert rtc.demangle_all(["_Z3bari"]) == {"_Z3bari": "_Z3bari"}
    err = capsys.readouterr().err
    assert err.count("kernel names stay mangled") == 1 and problem in err


@pytest.mark.usefixtures("fresh_demangler")
def test_demangle_reads_clang_internal_linkage_suffixes() -> None:
    if rtc.find_llvm_tool("llvm-cxxfilt") is None:
        pytest.skip("needs llvm-cxxfilt (ROCm)")
    names = ["_Z3fooPi", "_ZL3barPi.intern.0123abcd", "k_plain"]
    assert rtc.demangle_all(names) == {
        "_Z3fooPi": "foo(int*)",
        "_ZL3barPi.intern.0123abcd": "bar(int*) (.intern.0123abcd)",
        "k_plain": "k_plain",
    }


@pytest.mark.usefixtures("fresh_demangler")
def test_demangle_names_with_line_breaks(capsys: pytest.CaptureFixture[str]) -> None:
    if rtc.find_llvm_tool("llvm-cxxfilt") is None:
        pytest.skip("needs llvm-cxxfilt (ROCm)")
    # A quoted assembly symbol can have any of them; the other names are
    # demangled all the same.
    names = ["_Z3fooPi", "nl\nx", "cr\rx", "ff\fx", "_Z3barPi"]
    assert rtc.demangle_all(names) == {
        "_Z3fooPi": "foo(int*)",
        "nl\nx": "nl\nx",
        "cr\rx": "cr\rx",
        "ff\fx": "ff\fx",
        "_Z3barPi": "bar(int*)",
    }
    assert capsys.readouterr().err == ""
