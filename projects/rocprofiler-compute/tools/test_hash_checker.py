# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Tests for tools/config_management/hash_checker.py.

Run from the project directory:
    python3 -m pytest tools/test_hash_checker.py
"""

import json

from config_management import hash_checker


def test_an_edit_without_a_sync_fails_the_check(tmp_path, monkeypatch):
    docs_file = tmp_path / "docs" / "data" / "metrics" / "gfx942_metrics.yaml"
    docs_file.parent.mkdir(parents=True)
    docs_file.write_text("Busy metrics: {}\n", encoding="utf-8")
    hash_file = tmp_path / ".config_hashes.json"
    hash_file.write_text(json.dumps(hash_checker.file_hashes(tmp_path)), "utf-8")
    monkeypatch.setattr(hash_checker, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(hash_checker, "HASH_FILE", hash_file)
    assert hash_checker.main() == 0

    docs_file.write_text("Busy metrics: {Busy Cycles: {}}\n", encoding="utf-8")

    assert hash_checker.main() == 1
