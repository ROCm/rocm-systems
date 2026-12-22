# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""Canaries on the unmodified tree: the assumptions the gates make about the real files still hold."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import pytest
import s2
from conftest import REPO, edit, has_rocm_headers, needs_build

from dme_sync import common as c
from dme_sync import gates, runner


def tree_copy(tmp_path: Path) -> Path:
    root = tmp_path / "tree"
    s2.copy_tree(REPO, root)
    return root


def make_runner(root: Path, tmp_path: Path) -> runner.Runner:
    return runner.Runner(root, root, Path(tempfile.mkdtemp(dir=tmp_path)))


def test_with_fake_accepts_exactly_the_fakes_knobs_without_the_file_knobs():
    fake = (REPO / s2.FAKE).read_text()
    knobs = set(re.findall(r'"(RDC_FAKE_[A-Z0-9_]+)"', fake))
    test = (REPO / s2.UNIT_TEST).read_text()
    table = re.search(r"constexpr const char\* kKnobs\[\] = \{(.*?)\};", test, re.S)
    assert table, (
        "kKnobs is gone from test_field_values.cc: point this test and Runner.CANARY in "
        "dme_sync/runner.py at the new knob check"
    )
    listed = set(re.findall(r'"(RDC_FAKE_[A-Z0-9_]+)"', table.group(1)))
    assert set(gates.FILE_KNOBS) <= knobs
    allowed = knobs - set(gates.FILE_KNOBS)
    assert listed == allowed, (
        f"kKnobs in {s2.UNIT_TEST} must name each RDC_FAKE_* knob of {s2.FAKE} except "
        f"{' and '.join(gates.FILE_KNOBS)}: add {sorted(allowed - listed) or 'nothing'}, "
        f"remove {sorted(listed - allowed) or 'nothing'}"
    )


@needs_build
def test_target_canary_holds_here_and_fails_without_the_knob_check(tmp_path):
    root = tree_copy(tmp_path)
    ok, note = make_runner(root, tmp_path).canary()
    assert ok, note
    edit(
        root,
        s2.UNIT_TEST,
        "ASSERT_TRUE(is_knob(knob.first))",
        "ASSERT_TRUE(true || is_knob(knob.first))",
    )
    ok, note = make_runner(root, tmp_path).canary()
    assert not ok and note == "with_fake does not reject RDC_FAKE_LOG / RDC_FAKE_ARM"
    test = root / s2.UNIT_TEST
    test.write_text(test.read_text() + "\nthis is not C++;\n")
    with pytest.raises(c.StepError, match="update it in dme_sync/runner.py"):
        make_runner(root, tmp_path).canary()


@needs_build
def test_unit_tests_build_and_pass_on_the_tree(tmp_path):
    res = make_runner(tree_copy(tmp_path), tmp_path).unit_tests()
    assert res["built"] and res["passed"], res["log"][-2000:]


def short(key: str) -> str:
    """'(anonymous namespace)::load_config_locked()' -> 'load_config_locked'. A test body keeps its
    test's class ('Counters_X_Test::TestBody'), so that a call in another test does not match."""
    parts = key.replace("(anonymous namespace)::", "").split("(", 1)[0].split("::")
    return "::".join(parts[-2:]) if parts[-1] == "TestBody" else parts[-1]


@needs_build
def test_dangerous_references_of_the_base_match_the_documented_list(tmp_path):
    tus = {k: v for k, v in gates.G7_TUS.items() if k in gates.DANGEROUS_BASE_FUNCTIONS}
    objs = make_runner(tree_copy(tmp_path), tmp_path).compile_objects(tus)
    for tu, documented in gates.DANGEROUS_BASE_FUNCTIONS.items():
        base = objs[tu]["base"]
        assert base is not None, f"{tu} does not compile: {objs[tu]['log'][-500:]}"
        found = {short(k) for keys in base["dangerous"].values() for k in keys}
        assert found == documented, (
            f"{gates.G7_TUS[tu]}: the functions that reference file, process or network calls "
            f"changed; in DANGEROUS_BASE_FUNCTIONS[{tu!r}] of "
            f"projects/rdc/tools/dme_sync/gates.py, add {sorted(found - documented) or 'nothing'} "
            f"and remove {sorted(documented - found) or 'nothing'}"
        )


@needs_build
def test_the_g7_units_compile_here(tmp_path):
    tus = dict(gates.G7_TUS)
    if not has_rocm_headers():
        tus.pop("rocp")
    objs = make_runner(tree_copy(tmp_path), tmp_path).compile_objects(tus)
    broken = {tu: info["log"][-300:] for tu, info in objs.items() if info["head"] is None}
    assert broken == {}


def test_the_first_changelog_section_has_one_added_heading():
    # restore_field() in s2.py, which plays the agent, writes its entry under it. CHANGELOG.md does
    # not start these tests (test_workflow.py), so a change to this layout, like the heading
    # #14397 added, fails here when they next run.
    text = (REPO / c.CHANGELOG).read_text()
    at = s2.changelog_entry_at(text)  # raises, naming the fixture, on another layout
    assert text[:at].endswith("\n### Added\n\n")


def test_a_queued_read_keeps_the_status_g11_expects():
    # read_smi_field_ starts every value as AMDSMI_STATUS_NOT_SUPPORTED and a queued asynchronous
    # read leaves it; fetch_smi_field converts it on return to RDC_ST_NOT_SUPPORTED, the status
    # G11 takes as a first read still running (QUEUED_STATUS).
    fetcher = (REPO / c.FETCHER).read_text()
    outer = fetcher[fetcher.index("rdc_status_t RdcMetricFetcherImpl::fetch_smi_field(") :]
    read_at = outer.index("rdc_status_t RdcMetricFetcherImpl::read_smi_field_(")
    assert (
        "value->status = Smi2RdcError(static_cast<amdsmi_status_t>(value->status));"
        in outer[:read_at]
    )
    body = outer[read_at:]
    body = body[: body.index("fetch_gpu_field_(")]  # where the asynchronous reads are dispatched
    assert "value->status = AMDSMI_STATUS_NOT_SUPPORTED;" in body
    smi_utils = (REPO / c.RDC / "rdc_libs/rdc/src/SmiUtils.cc").read_text()
    assert re.search(r"case AMDSMI_STATUS_NOT_SUPPORTED:\s*return RDC_ST_NOT_SUPPORTED;", smi_utils)
    header = (REPO / c.HEADER).read_text()
    statuses = header[header.index("typedef enum {") : header.index("} rdc_status_t;")]
    assert re.search(r"RDC_ST_OK = 0,[^\n]*\n\s*RDC_ST_NOT_SUPPORTED,", statuses)
    assert gates.QUEUED_STATUS == "1"


@needs_build
def test_the_first_read_of_an_asynchronous_field_shows_the_queued_status(tmp_path):
    # In each probe configuration the first PCIe throughput read finds nothing cached, so it
    # queues the read: its pass-0 row must show QUEUED_STATUS, or G11 compares such reads.
    root = tree_copy(tmp_path)
    names = [n for n, _ in gates.enum_entries((root / c.HEADER).read_text())]
    res = make_runner(root, tmp_path).field_probe(gates.probe_test(names))
    assert res["built"], res.get("log", "")[-2000:]
    rows = gates.probe_rows(res["base1"]["log"])
    first: dict[str, tuple[int, tuple]] = {}
    for (how, name, entity), value in rows.items():
        if how.startswith("P0") and name == "RDC_FI_PCIE_TX":
            if how not in first or int(entity) < first[how][0]:
                first[how] = (int(entity), value)
    # Every pass-0 configuration of the probe reads it.
    assert set(first) == {how for how, _, _ in rows if how.startswith("P0")}
    assert {how: v[1] for how, (_, v) in first.items() if v[1] != gates.QUEUED_STATUS} == {}
