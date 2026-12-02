# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Check SDK formula units against immutable native capture inputs."""

import hashlib
import json
import math
import re
from pathlib import Path

import pytest

from replay import evaluate, load_definitions

DATA = Path(__file__).with_name("data")
RECORDS = json.loads((DATA / "recorded-inputs.json").read_text(encoding="utf-8"))[
    "records"
]
NAMES = ["ALUStalledByLDS", "VALUBusy", "ValuPipeIssueUtil"]


@pytest.mark.parametrize("record", RECORDS, ids=[r["id"] for r in RECORDS])
@pytest.mark.parametrize("name", NAMES)
def test_current_formula_matches_full_cycle_reference(definitions, record, name):
    definition = definitions[name]
    actual = evaluate(definition["expression"], record["raw"])
    assert math.isclose(actual, record["corrected_reference"][name], rel_tol=1e-12)


@pytest.mark.parametrize("record", RECORDS, ids=[r["id"] for r in RECORDS])
def test_recorded_values_and_sources_are_unchanged(record):
    path = DATA / "native" / record["id"]
    native = (path / "counters.native.log").read_bytes()
    assert hashlib.sha256(native).hexdigest() == record["native_sha256"]
    values = {}
    for name, value in re.findall(rb"Name: (\S+) Value: ([0-9.eE+\-]+)", native):
        key = name.decode("ascii")
        values[key] = values.get(key, 0.0) + float(value)
    for name, value in record["raw"].items():
        assert math.isclose(values[name], value, rel_tol=1e-12)
    reference = (
        "legacy_reference" if record["phase"] == "before" else "corrected_reference"
    )
    for name in NAMES:
        assert math.isclose(
            record["measured"][name], record[reference][name], rel_tol=1e-12
        )
        assert math.isclose(values[name], record["measured"][name], rel_tol=1e-12)
    assert "errors=0" in (path / "workload.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("record", RECORDS, ids=[r["id"] for r in RECORDS])
def test_legacy_replay_is_four_times_current_on_identical_inputs(record):
    for name in NAMES:
        assert math.isclose(
            record["legacy_reference"][name],
            4 * record["corrected_reference"][name],
            rel_tol=1e-12,
        )


def test_other_architecture_units_are_preserved(config_file):
    definitions = load_definitions(config_file, "gfx1151")
    assert definitions["ALUStalledByLDS"]["expression"].startswith("400*")
