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
    assert listed == knobs - set(gates.FILE_KNOBS)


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
    with pytest.raises(c.StepError, match="update _build_unit_tests"):
        make_runner(root, tmp_path).canary()


@needs_build
def test_unit_tests_build_and_pass_on_the_tree(tmp_path):
    res = make_runner(tree_copy(tmp_path), tmp_path).unit_tests()
    assert res["built"] and res["passed"], res["log"][-2000:]


def short(key: str) -> str:
    """'(anonymous namespace)::load_config_locked()' -> 'load_config_locked'."""
    name = key.replace("(anonymous namespace)::", "")
    return name.split("(", 1)[0].rsplit("::", 1)[-1]


@needs_build
def test_dangerous_references_of_the_base_match_the_documented_list(tmp_path):
    tus = {k: v for k, v in gates.G7_TUS.items() if k in gates.DANGEROUS_BASE_FUNCTIONS}
    objs = make_runner(tree_copy(tmp_path), tmp_path).compile_objects(tus)
    for tu, documented in gates.DANGEROUS_BASE_FUNCTIONS.items():
        base = objs[tu]["base"]
        assert base is not None, f"{tu} does not compile: {objs[tu]['log'][-500:]}"
        found = {short(k) for keys in base["dangerous"].values() for k in keys}
        assert found == documented, tu


@needs_build
def test_the_g7_units_compile_here(tmp_path):
    tus = dict(gates.G7_TUS)
    if not has_rocm_headers():
        tus.pop("rocp")
    objs = make_runner(tree_copy(tmp_path), tmp_path).compile_objects(tus)
    broken = {tu: info["log"][-300:] for tu, info in objs.items() if info["head"] is None}
    assert broken == {}


def test_a_queued_read_keeps_the_status_g11_expects():
    # fetch_smi_field starts every value as NOT_SUPPORTED, and a queued asynchronous read leaves
    # it: G11 takes that status (QUEUED_STATUS) as a first read still running.
    fetcher = (REPO / c.FETCHER).read_text()
    body = fetcher[fetcher.index("rdc_status_t RdcMetricFetcherImpl::fetch_smi_field") :]
    body = body[: body.index("fetch_gpu_field_(")]  # where the asynchronous reads are dispatched
    assert "value->status = AMDSMI_STATUS_NOT_SUPPORTED;" in body
    header = (REPO / "projects/amdsmi/include/amd_smi/amdsmi.h").read_text()
    m = re.search(r"\bAMDSMI_STATUS_NOT_SUPPORTED\s*=\s*(\d+)", header)
    assert m and m.group(1) == gates.QUEUED_STATUS
